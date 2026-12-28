"""Fine-tune the OCR text recogniser on poor scans.

The training lines are made here, in many fonts and with varied damage, so the recogniser learns to read poor scans in
general. No invoice image is used. Two font families are kept back to check that it copes with fonts it has not seen.
"""
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

HEIGHT = 48  # what the recogniser expects
FONTS = ("arial", "arialbd", "ariali", "times", "timesbd", "timesi", "calibri", "calibrib", "verdana", "verdanab",
         "cour", "courbd", "consola", "consolab", "segoeui", "segoeuib", "trebuc", "trebucbd", "pala", "palab",
         "cambriab", "ARIALN", "ARIALNB", "BOOKOS", "LiberationSans-Regular", "LiberationSans-Bold",
         "LiberationSerif-Regular", "LiberationSerif-Bold", "LiberationMono-Regular", "DejaVuSans", "DejaVuSans-Bold")
HELD_OUT_FONTS = ("georgia", "georgiab", "tahoma", "tahomabd")
FONT_DIRS = ("C:/Windows/Fonts", "/usr/share/fonts", "/System/Library/Fonts", "/Library/Fonts")
WORDS = """Invoice Quotation Purchase Order Sales Tax Total Subtotal Grand Net Amount Payable Due Date Number No Ref Bill To
Deliver Supplier Description Qty Rate Price Unit Quantity Item Company Limited Traders Industries Enterprises Solutions
Associates Supplies Lahore Karachi Islamabad Faisalabad Multan Sialkot Pakistan Paper Printer Cable Copper Steel Chair Desk
Table Cabinet Light Panel Fan Safety Helmet Gloves Motor Pump Bearing Belt Seal Box Roll Film Tape Pallet Label Poster
Banner Card Monitor Laptop Keyboard Switch Drive Toner Marker Binder Shelf Office Heavy Duty Small Large Wireless External
Fire First Aid Kit Pack Pair Ream Coil Set Piece Meter Water Chemical Filter Valve Pipe Paint Brush Lamp Socket Service
Repair Monthly Annual Delivery Payment Terms Days Account Bank Branch Phone Email Address Street Road Floor""".split()
MONTHS = "January February March April May June July August September October November December".split()


def _font_paths(names):
    found = {p.stem: str(p) for d in FONT_DIRS if Path(d).exists() for p in Path(d).rglob("*.ttf")}
    found |= {p.stem: str(p) for d in FONT_DIRS if Path(d).exists() for p in Path(d).rglob("*.TTF")}
    return [found[n] for n in names if n in found]


def random_text(r: random.Random) -> str:
    """Mostly numbers, dates and codes: there a misread character cannot be guessed from the word around it."""
    kind = r.random()
    number = int(10 ** r.uniform(0, 7.3))
    if kind < 0.30:
        return f"{number:,}.{r.choice(['00', '00', '00', f'{r.randint(0, 99):02d}'])}"
    if kind < 0.42:
        return f"{number % 10000:,}" if r.random() < 0.5 else str(r.randint(1, 999))
    if kind < 0.57:
        d, m, y = r.randint(1, 28), r.randint(1, 12), r.randint(2019, 2031)
        return r.choice([f"{d:02d}/{m:02d}/{y}", f"{d:02d}-{m:02d}-{y}", f"{d:02d}.{m:02d}.{y}", f"{y}-{m:02d}-{d:02d}",
                         f"{d:02d} {MONTHS[m - 1][:3]} {y}", f"{MONTHS[m - 1]} {d:02d}, {y}"])
    if kind < 0.75:
        prefix = r.choice(["PO", "QUO", "INV", "SI", "BILL", "GRN", "DEMO", str(r.randint(2019, 2031)),
                           "".join(r.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=r.randint(1, 4)))])
        return prefix + r.choice("---/") + str(r.randint(1, 99999)).zfill(r.choice([1, 4, 5])) + r.choice(["", "", "", "A", "-R", "/1"])
    words = r.sample(WORDS, r.randint(1, 4))
    if r.random() < 0.3:  # sizes and model numbers
        words.append(r.choice([f"{r.randint(1, 99)}{r.choice(['A', 'kg', 'HP', 'TB', 'm', ' inch', '%'])}",
                               f"{r.choice('ABV')}{r.randint(1, 99)}", str(r.randint(100, 9999))]))
    text = " ".join(words)
    text = r.choice([text, text, text.capitalize(), text.upper()])
    return text + r.choice(["", "", "", ":"])


def damage(image: np.ndarray, r: random.Random) -> np.ndarray:
    """Scan damage of random strength: low resolution, blur, fading, noise and compression."""
    height, width = image.shape
    # One in five stays clean, so normal scans are not forgotten. Most of the rest are bad.
    strength = r.choices([0, r.uniform(0, 0.6), r.uniform(0.6, 1)], [0.2, 0.2, 0.6])[0]
    if strength:
        if r.random() < 0.5:  # already soft before it was scanned again
            image = cv2.GaussianBlur(image, (0, 0), r.uniform(0.3, 1.0))
        scale = r.uniform(0.42, 0.65) if strength > 0.6 else 1 - strength * r.uniform(0.35, 0.55)
        small = cv2.resize(image, (max(8, round(width * scale)), max(8, round(height * scale))),
                           interpolation=r.choice([cv2.INTER_LINEAR, cv2.INTER_AREA]))
        small = cv2.GaussianBlur(small, (0, 0), 0.1 + strength * r.uniform(0.2, 0.8)).astype(np.float32)
        low, high = r.uniform(0, 50) * strength, 255 * (1 - strength * r.uniform(0, 0.35))
        small = low + small * (high - low) / 255
        small += np.random.default_rng(r.randrange(2 ** 32)).normal(0, strength * r.uniform(2, 18), small.shape)
        small = small.clip(0, 255).astype(np.uint8)
        if r.random() < 0.8:
            quality = [cv2.IMWRITE_JPEG_QUALITY, r.randint(20, 80)]
            small = cv2.imdecode(cv2.imencode(".jpg", small, quality)[1], cv2.IMREAD_GRAYSCALE)
        image = cv2.resize(small, (width, height), interpolation=r.choice([cv2.INTER_CUBIC, cv2.INTER_LINEAR]))
    return image


def make_line(r: random.Random, fonts) -> tuple[np.ndarray, str]:
    """Return (greyscale crop resized to the recogniser's height, its text)."""
    text, size = random_text(r), round(r.triangular(12, 24, 15))
    font = ImageFont.truetype(r.choice(fonts), size)
    x0, y0, x1, y1 = font.getbbox(text)
    pad = 24
    page = Image.new("L", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad), 255)
    draw, ink = ImageDraw.Draw(page), r.randint(0, 90)
    if r.random() < 0.12:  # white on dark, as in table headings
        draw.rectangle((0, 0, *page.size), fill=r.randint(30, 110))
        ink = 255
    draw.text((pad - x0, pad - y0), text, font=font, fill=ink)
    if r.random() < 0.2:  # a table rule near the text
        y = r.choice([pad - r.randint(5, 10), pad + y1 - y0 + r.randint(5, 10)])
        draw.line((0, y, page.width, y), fill=r.randint(80, 200))
    if r.random() < 0.3:
        page = page.rotate(r.uniform(-1, 1), resample=Image.BICUBIC, fillcolor=page.getpixel((0, 0)))
    image = damage(np.asarray(page), r)
    # Text detection leaves an uneven margin around the text, so the crop does too.
    height = y1 - y0
    top, bottom = (r.uniform(0.1, 0.6) * height for _ in range(2))
    left, right = (r.uniform(0.05, 0.6) * height for _ in range(2))
    crop = image[max(0, round(pad - top)):round(pad + height + bottom), max(0, round(pad - left)):round(pad + x1 - x0 + right)]
    return cv2.resize(crop, (max(16, round(crop.shape[1] * HEIGHT / crop.shape[0])), HEIGHT)), text


def _make(args):
    seed, count, names = args
    r, fonts = random.Random(seed), _font_paths(names)
    return [make_line(r, fonts) for _ in range(count)]


def make_lines(count: int, seed: int, fonts=FONTS, workers: int = 5) -> list[tuple[np.ndarray, str]]:
    if not _font_paths(fonts):
        raise RuntimeError("None of the training fonts were found on this computer.")
    jobs = [(seed * 100_003 + i, 500, fonts) for i in range(-(-count // 500))]
    with ProcessPoolExecutor(workers) as pool:
        return [line for part in pool.map(_make, jobs) for line in part][:count]


def _plan(lines, size, r=None) -> list[list[int]]:
    """Choose the lines for each batch: similar lengths together, so little is padding. Long lines go in smaller
    batches, because running out of GPU memory makes training many times slower."""
    widths = [max(320, image.shape[1]) for image, _ in lines]
    order = sorted(range(len(lines)), key=lambda i: widths[i] * (r.uniform(0.9, 1.1) if r else 1))
    groups, group, widest = [], [], 0
    for i in order:
        if group and (len(group) + 1) * max(widest, widths[i]) > size * 320:
            groups.append(group)
            group, widest = [], 0
        group.append(i)
        widest = max(widest, widths[i])
    if group:
        groups.append(group)
    if r:
        r.shuffle(groups)
    return groups


def _batches(lines, plan):
    for group in plan:
        width = max(320, max(lines[i][0].shape[1] for i in group))
        batch = torch.zeros(len(group), 3, HEIGHT, width)
        for n, i in enumerate(group):
            image = torch.from_numpy(lines[i][0]).float() / 127.5 - 1
            batch[n, :, :, :image.shape[1]] = image
        yield batch, [lines[i][1] for i in group]


class Recogniser:
    """The recogniser inside a RapidOCR engine that uses the PyTorch backend."""

    def __init__(self, engine):
        recogniser = engine._load_rec_model()  # RapidOCR loads it on first use
        self.model, self.device = recogniser.session.predictor, recogniser.session.device
        self.characters = recogniser.postprocess_op.character
        self._index = {c: i for i, c in enumerate(self.characters)}
        self._logits = None
        # The model returns probabilities; training is more stable on the values before that step.
        self.model.head.ctc_head.fc.register_forward_hook(lambda _m, _i, out: setattr(self, "_logits", out))

    def logits(self, batch):
        self.model(batch.to(self.device))
        return self._logits

    def encode(self, text):
        return [self._index[c] for c in text]

    def decode(self, best) -> str:
        return "".join(self.characters[c] for c, previous in zip(best, [0, *best]) if c and c != previous)

    @torch.inference_mode()
    def accuracy(self, lines) -> float:
        """Share of lines read exactly, ignoring spaces."""
        right = 0
        for batch, texts in _batches(lines, _plan(lines, 16)):
            for row, text in zip(self.logits(batch).argmax(-1).tolist(), texts):
                right += self.decode(row).replace(" ", "") == text.replace(" ", "")
        return right / len(lines)


def fine_tune(engine, lines, validation, epochs: int = 3, learning_rate: float = 3e-4, batch_size: int = 16,
              seed: int = 0, log=print) -> dict:
    """Train the recogniser inside engine and return its best weights."""
    recogniser = Recogniser(engine)
    model = recogniser.model.eval()  # keeps the normalisation statistics learned from real text
    parameters = [p for p in model.parameters()]
    for p in parameters:
        p.requires_grad_(True)
    optimiser = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=0.01)
    r = random.Random(seed)
    plans = [_plan(lines, batch_size, r) for _ in range(epochs)]
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, learning_rate, pct_start=0.1,
                                                   total_steps=sum(map(len, plans)))
    loss_fn = torch.nn.CTCLoss(zero_infinity=True)
    best = recogniser.accuracy(validation)
    weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    log(f"before training: {best:.1%} of validation lines right")
    for epoch, plan in enumerate(plans, 1):
        total = 0.0
        for batch, texts in _batches(lines, plan):
            log_probabilities = recogniser.logits(batch).float().log_softmax(-1).transpose(0, 1)
            targets = [recogniser.encode(t) for t in texts]
            loss = loss_fn(log_probabilities, torch.tensor([c for t in targets for c in t], device=recogniser.device),
                           torch.full((len(texts),), log_probabilities.shape[0]), torch.tensor([len(t) for t in targets]))
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 5.0)
            optimiser.step()
            schedule.step()
            total += float(loss.detach()) * len(texts)
        accuracy = recogniser.accuracy(validation)
        log(f"epoch {epoch}: loss {total / len(lines):.4f}, {accuracy:.1%} of validation lines right")
        if accuracy > best:
            best, weights = accuracy, {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(weights)
    return weights
