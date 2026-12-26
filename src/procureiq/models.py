"""Database tables. Money is stored as whole rupees."""
from datetime import date

from sqlalchemy import BigInteger, ForeignKey, String, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    type_annotation_map = {str: String(200)}


class Supplier(Base):
    __tablename__ = "suppliers"
    supplier_id: Mapped[str] = mapped_column(primary_key=True)
    name: Mapped[str]
    category: Mapped[str]
    city: Mapped[str]
    tax_no: Mapped[str]


class Employee(Base):
    __tablename__ = "employees"
    employee_id: Mapped[str] = mapped_column(primary_key=True)
    name: Mapped[str]
    department: Mapped[str]
    role: Mapped[str]
    approval_limit: Mapped[int] = mapped_column(BigInteger)


class ApprovalLimit(Base):
    """Delegation of authority. A null limit means unlimited."""
    __tablename__ = "doa_matrix"
    role: Mapped[str] = mapped_column(primary_key=True)
    approval_limit_pkr: Mapped[int | None] = mapped_column(BigInteger)


class Requisition(Base):
    """One purchase, from request to invoice. Everything else hangs off it."""
    __tablename__ = "requisitions"
    purchase_id: Mapped[str] = mapped_column(primary_key=True)
    requisition_date: Mapped[date]
    department: Mapped[str]
    category: Mapped[str]
    requester_id: Mapped[str] = mapped_column(ForeignKey("employees.employee_id"))

    requester: Mapped[Employee] = relationship()
    quotations: Mapped[list["Quotation"]] = relationship(order_by="Quotation.quotation_id")
    approvals: Mapped[list["Approval"]] = relationship(order_by="Approval.approval_id")
    purchase_orders: Mapped[list["PurchaseOrder"]] = relationship(order_by="PurchaseOrder.po_id")
    goods_receipts: Mapped[list["GoodsReceipt"]] = relationship(order_by="GoodsReceipt.grn_id")
    invoices: Mapped[list["Invoice"]] = relationship(order_by="Invoice.invoice_id")


class PurchaseChild:
    purchase_id: Mapped[str] = mapped_column(ForeignKey("requisitions.purchase_id"), index=True)


class Totals:
    subtotal: Mapped[int] = mapped_column(BigInteger)
    tax: Mapped[int] = mapped_column(BigInteger)
    total: Mapped[int] = mapped_column(BigInteger)


class PricedLine:
    id: Mapped[int] = mapped_column(primary_key=True)
    line_no: Mapped[int]
    item: Mapped[str]
    quantity: Mapped[int]
    unit_price: Mapped[int] = mapped_column(BigInteger)
    amount: Mapped[int] = mapped_column(BigInteger)


class Quotation(PurchaseChild, Totals, Base):
    __tablename__ = "quotations"
    quotation_id: Mapped[str] = mapped_column(primary_key=True)
    supplier_id: Mapped[str] = mapped_column(ForeignKey("suppliers.supplier_id"))
    quotation_date: Mapped[date]
    delivery_days: Mapped[int]
    payment_terms: Mapped[str]
    selected: Mapped[bool]
    selection_reason: Mapped[str | None]
    lines: Mapped[list["QuotationLine"]] = relationship(order_by="QuotationLine.line_no")


class QuotationLine(PricedLine, Base):
    __tablename__ = "quotation_lines"
    quotation_id: Mapped[str] = mapped_column(ForeignKey("quotations.quotation_id"), index=True)


class PurchaseOrder(PurchaseChild, Totals, Base):
    __tablename__ = "purchase_orders"
    po_id: Mapped[str] = mapped_column(primary_key=True)
    supplier_id: Mapped[str] = mapped_column(ForeignKey("suppliers.supplier_id"), index=True)
    quotation_id: Mapped[str] = mapped_column(ForeignKey("quotations.quotation_id"))
    po_date: Mapped[date]
    lines: Mapped[list["POLine"]] = relationship(order_by="POLine.line_no")


class POLine(PricedLine, Base):
    __tablename__ = "po_lines"
    po_id: Mapped[str] = mapped_column(ForeignKey("purchase_orders.po_id"), index=True)


class Approval(PurchaseChild, Base):
    __tablename__ = "approvals"
    approval_id: Mapped[str] = mapped_column(primary_key=True)
    po_id: Mapped[str] = mapped_column(ForeignKey("purchase_orders.po_id"))
    approver_id: Mapped[str] = mapped_column(ForeignKey("employees.employee_id"))
    approval_date: Mapped[date]
    amount_approved: Mapped[int] = mapped_column(BigInteger)
    approver: Mapped[Employee] = relationship()


class GoodsReceipt(PurchaseChild, Base):
    __tablename__ = "goods_receipts"
    grn_id: Mapped[str] = mapped_column(primary_key=True)
    po_id: Mapped[str] = mapped_column(ForeignKey("purchase_orders.po_id"))
    receipt_date: Mapped[date]
    received_by: Mapped[str] = mapped_column(ForeignKey("employees.employee_id"))
    lines: Mapped[list["GoodsReceiptLine"]] = relationship(order_by="GoodsReceiptLine.id")


class GoodsReceiptLine(Base):
    __tablename__ = "goods_receipt_lines"
    id: Mapped[int] = mapped_column(primary_key=True)
    grn_id: Mapped[str] = mapped_column(ForeignKey("goods_receipts.grn_id"), index=True)
    item: Mapped[str]
    quantity: Mapped[int]


class Invoice(PurchaseChild, Totals, Base):
    __tablename__ = "invoices"
    invoice_id: Mapped[str] = mapped_column(primary_key=True)
    po_id: Mapped[str] = mapped_column(ForeignKey("purchase_orders.po_id"))
    supplier_id: Mapped[str] = mapped_column(ForeignKey("suppliers.supplier_id"))
    invoice_no: Mapped[str]
    invoice_date: Mapped[date]
    lines: Mapped[list["InvoiceLine"]] = relationship(order_by="InvoiceLine.line_no")


class InvoiceLine(PricedLine, Base):
    __tablename__ = "invoice_lines"
    invoice_id: Mapped[str] = mapped_column(ForeignKey("invoices.invoice_id"), index=True)


def make_engine(url: str):
    engine = create_engine(url)
    if engine.dialect.name == "sqlite":
        # SQLite ignores foreign keys unless asked on every connection.
        @event.listens_for(engine, "connect")
        def _enable_foreign_keys(connection, _record):
            connection.execute("PRAGMA foreign_keys=ON")
    return engine
