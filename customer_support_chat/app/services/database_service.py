"""Allow-listed SQLite business operations used by the database graph branch."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from typing import Any, Literal

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from customer_support_chat.app.core.settings import chat_model_extra_body, get_settings


DatabaseAction = Literal[
    "list_user_flights", "search_flights", "list_hotels", "list_cars", "list_excursions",
    "cancel_ticket", "update_ticket_flight",
    "book_hotel", "update_hotel", "cancel_hotel",
    "book_car", "update_car", "cancel_car",
    "book_excursion", "update_excursion", "cancel_excursion",
]


class DatabasePlan(BaseModel):
    operation: Literal["read", "write"]
    action: DatabaseAction
    domain: Literal["flight", "hotel", "car", "excursion"]
    parameters: dict[str, Any] = Field(default_factory=dict)
    summary: str
    confidence: float = Field(ge=0.0, le=1.0)
    missing_fields: list[str] = Field(default_factory=list)


class DatabaseService:
    def __init__(self) -> None:
        settings = get_settings()
        self.db_path = settings.SQLITE_DB_PATH
        self.planner = ChatOpenAI(
            model=settings.OPENAI_MODEL,
            openai_api_key=settings.OPENAI_API_KEY,
            openai_api_base=settings.OPENAI_BASE_URL or None,
            extra_body=chat_model_extra_body(),
            temperature=0,
            max_tokens=700,
        ).with_structured_output(DatabasePlan)

    def plan(self, query: str, domain: str) -> DatabasePlan:
        plan = self.planner.invoke(
            "你是旅行客服数据库操作规划器。只可选择给定 action，不生成 SQL。\n"
            "READ: list_user_flights, search_flights, list_hotels, list_cars, list_excursions。\n"
            "WRITE: cancel_ticket(ticket_no), update_ticket_flight(ticket_no,new_flight_id), "
            "book_hotel/update_hotel/cancel_hotel(hotel_id,checkin_date?,checkout_date?), "
            "book_car/update_car/cancel_car(rental_id,start_date?,end_date?), "
            "book_excursion/update_excursion/cancel_excursion(recommendation_id,details?)。\n"
            "参数不足时列入 missing_fields，不要猜测编号。summary 用中文明确列出操作和关键参数。\n"
            f"已识别领域：{domain}\n用户请求：{query}"
        )
        write_actions = {
            "cancel_ticket", "update_ticket_flight", "book_hotel", "update_hotel",
            "cancel_hotel", "book_car", "update_car", "cancel_car",
            "book_excursion", "update_excursion", "cancel_excursion",
        }
        plan.operation = "write" if plan.action in write_actions else "read"
        required = {
            "cancel_ticket": ("ticket_no",),
            "update_ticket_flight": ("ticket_no", "new_flight_id"),
            "book_hotel": ("hotel_id",), "update_hotel": ("hotel_id",), "cancel_hotel": ("hotel_id",),
            "book_car": ("rental_id",), "update_car": ("rental_id",), "cancel_car": ("rental_id",),
            "book_excursion": ("recommendation_id",), "update_excursion": ("recommendation_id", "details"),
            "cancel_excursion": ("recommendation_id",),
        }
        plan.missing_fields = sorted(set(plan.missing_fields) | {
            field for field in required.get(plan.action, ()) if plan.parameters.get(field) in (None, "")
        })
        return plan

    @staticmethod
    def operation_id(plan: dict[str, Any], passenger_id: str) -> str:
        bound = {"passenger_id": passenger_id, "action": plan["action"], "parameters": plan["parameters"]}
        return hashlib.sha256(
            json.dumps(bound, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @contextmanager
    def _connection(self):
        """Commit/rollback the transaction and always release the Windows file handle."""
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    @staticmethod
    def _rows(cursor: sqlite3.Cursor) -> list[dict[str, Any]]:
        return [dict(row) for row in cursor.fetchall()]

    def execute_read(self, plan: dict[str, Any], passenger_id: str) -> dict[str, Any]:
        action, params = plan["action"], plan.get("parameters", {})
        with self._connection() as connection:
            if action == "list_user_flights":
                cursor = connection.execute(
                    """SELECT t.ticket_no,t.book_ref,f.flight_id,f.flight_no,
                    f.departure_airport,f.arrival_airport,f.scheduled_departure,
                    f.scheduled_arrival,f.status,tf.fare_conditions
                    FROM tickets t JOIN ticket_flights tf ON t.ticket_no=tf.ticket_no
                    JOIN flights f ON f.flight_id=tf.flight_id WHERE t.passenger_id=?
                    ORDER BY f.scheduled_departure""",
                    (passenger_id,),
                )
            elif action == "search_flights":
                clauses, values = [], []
                for field in ("flight_no", "departure_airport", "arrival_airport", "status"):
                    if params.get(field):
                        clauses.append(f"{field} = ?")
                        values.append(str(params[field]))
                sql = "SELECT * FROM flights" + (" WHERE " + " AND ".join(clauses) if clauses else "")
                cursor = connection.execute(sql + " ORDER BY scheduled_departure LIMIT 20", values)
            elif action == "list_hotels":
                cursor = connection.execute(
                    "SELECT * FROM hotels WHERE (? IS NULL OR location LIKE ?) ORDER BY id LIMIT 20",
                    (params.get("location"), f"%{params.get('location', '')}%"),
                )
            elif action == "list_cars":
                cursor = connection.execute(
                    "SELECT * FROM car_rentals WHERE (? IS NULL OR location LIKE ?) ORDER BY id LIMIT 20",
                    (params.get("location"), f"%{params.get('location', '')}%"),
                )
            elif action == "list_excursions":
                cursor = connection.execute(
                    "SELECT * FROM trip_recommendations WHERE (? IS NULL OR location LIKE ?) ORDER BY id LIMIT 20",
                    (params.get("location"), f"%{params.get('location', '')}%"),
                )
            else:
                raise ValueError(f"Action {action} is not an allowed READ operation")
            rows = self._rows(cursor)
        return {"ok": True, "action": action, "count": len(rows), "rows": rows}

    def execute_write(self, plan: dict[str, Any], passenger_id: str) -> dict[str, Any]:
        action, params = plan["action"], plan.get("parameters", {})
        operation_id = self.operation_id(plan, passenger_id)
        with self._connection() as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS operation_audit (
                operation_id TEXT PRIMARY KEY, action TEXT NOT NULL, parameters TEXT NOT NULL,
                passenger_id TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP)"""
            )
            existing = connection.execute(
                "SELECT status FROM operation_audit WHERE operation_id=?", (operation_id,)
            ).fetchone()
            if existing and existing["status"] == "completed":
                return {"ok": True, "duplicate": True, "operation_id": operation_id, "message": "该操作已执行，未重复提交。"}

            cursor = self._execute_allowed_write(connection, action, params, passenger_id)
            if cursor.rowcount <= 0:
                raise ValueError("目标数据不存在、无权访问或当前状态不允许修改")
            connection.execute(
                "INSERT OR REPLACE INTO operation_audit(operation_id,action,parameters,passenger_id,status) VALUES(?,?,?,?,?)",
                (operation_id, action, json.dumps(params, ensure_ascii=False, default=str), passenger_id, "completed"),
            )
        return {"ok": True, "duplicate": False, "operation_id": operation_id, "message": "操作已成功执行。"}

    @staticmethod
    def _execute_allowed_write(
        connection: sqlite3.Connection, action: str, params: dict[str, Any], passenger_id: str
    ) -> sqlite3.Cursor:
        if action == "cancel_ticket":
            ticket_no = params["ticket_no"]
            owned = connection.execute(
                "SELECT 1 FROM tickets WHERE ticket_no=? AND passenger_id=?", (ticket_no, passenger_id)
            ).fetchone()
            if not owned:
                raise ValueError("机票不存在或不属于当前用户")
            connection.execute("DELETE FROM boarding_passes WHERE ticket_no=?", (ticket_no,))
            connection.execute("DELETE FROM ticket_flights WHERE ticket_no=?", (ticket_no,))
            return connection.execute("DELETE FROM tickets WHERE ticket_no=? AND passenger_id=?", (ticket_no, passenger_id))
        if action == "update_ticket_flight":
            return connection.execute(
                """UPDATE ticket_flights SET flight_id=? WHERE ticket_no=? AND EXISTS
                (SELECT 1 FROM tickets WHERE ticket_no=? AND passenger_id=?)""",
                (params["new_flight_id"], params["ticket_no"], params["ticket_no"], passenger_id),
            )
        table_specs = {
            "book_hotel": ("hotels", "id", "hotel_id", {"booked": 1}),
            "cancel_hotel": ("hotels", "id", "hotel_id", {"booked": 0}),
            "update_hotel": ("hotels", "id", "hotel_id", {k: params[k] for k in ("checkin_date", "checkout_date") if params.get(k)}),
            "book_car": ("car_rentals", "id", "rental_id", {"booked": 1}),
            "cancel_car": ("car_rentals", "id", "rental_id", {"booked": 0}),
            "update_car": ("car_rentals", "id", "rental_id", {k: params[k] for k in ("start_date", "end_date") if params.get(k)}),
            "book_excursion": ("trip_recommendations", "id", "recommendation_id", {"booked": 1}),
            "cancel_excursion": ("trip_recommendations", "id", "recommendation_id", {"booked": 0}),
            "update_excursion": ("trip_recommendations", "id", "recommendation_id", {"details": params.get("details")}),
        }
        if action not in table_specs:
            raise ValueError(f"Action {action} is not an allowed WRITE operation")
        table, id_column, param_name, updates = table_specs[action]
        updates = {key: value for key, value in updates.items() if value is not None}
        if not updates:
            raise ValueError("没有可更新的参数")
        assignments = ", ".join(f"{column}=?" for column in updates)
        return connection.execute(
            f"UPDATE {table} SET {assignments} WHERE {id_column}=?",
            [*updates.values(), params[param_name]],
        )


database_service = DatabaseService()
