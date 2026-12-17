"""Optional paho-mqtt client bridge with env/secrets config and graceful offline fallback."""

from __future__ import annotations

import json
import math
import os
import threading
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from src.config import ILLUSTRATIVE_SENSOR_RANGES, SENSOR_COLUMNS


class MqttPayloadError(ValueError):
    """Raised when an incoming MQTT telemetry payload fails schema/range checks."""


@dataclass(frozen=True)
class MqttConfig:
    """Non-hardcoded MQTT connection settings sourced from env or Streamlit secrets."""

    broker_host: str = ""
    broker_port: int = 1883
    topic: str = "industrial/forensics/+/telemetry"
    username: str = ""
    password: str = ""
    use_tls: bool = False
    client_id: str = "iff-dashboard-listener"

    @property
    def is_configured(self) -> bool:
        """Return True only when an external broker host is explicitly set."""
        return bool(self.broker_host.strip())

    def safe_summary(self) -> dict[str, Any]:
        """Return non-sensitive config summary (never exposes password/secrets)."""
        return {
            "is_configured": self.is_configured,
            "broker_host": self.broker_host or "(not configured — offline simulation mode)",
            "broker_port": self.broker_port,
            "topic": self.topic,
            "username_set": bool(self.username),
            "password_set": bool(self.password),
            "use_tls": self.use_tls,
            "client_id": self.client_id,
        }


def load_mqtt_config(secrets: Any | None = None) -> MqttConfig:
    """Load MQTT config from environment variables first, falling back to st.secrets['mqtt']."""
    sec_mqtt: dict[str, Any] = {}
    if secrets is None:
        try:
            import streamlit as st

            sec_mqtt = dict(st.secrets.get("mqtt", {})) if hasattr(st, "secrets") else {}
        except Exception:  # noqa: BLE001 - Streamlit raises FileNotFound/SecretNotFound when unconfigured
            sec_mqtt = {}
    elif isinstance(secrets, dict):
        sec_mqtt = dict(secrets.get("mqtt", secrets))

    host = str(os.getenv("MQTT_BROKER_HOST") or sec_mqtt.get("broker_host") or "").strip()
    raw_port = os.getenv("MQTT_BROKER_PORT") or sec_mqtt.get("broker_port") or 1883
    try:
        port = int(raw_port)
    except (TypeError, ValueError):
        port = 1883

    topic = str(
        os.getenv("MQTT_TOPIC") or sec_mqtt.get("topic") or "industrial/forensics/+/telemetry"
    ).strip()
    username = str(os.getenv("MQTT_USERNAME") or sec_mqtt.get("username") or "").strip()
    password = str(os.getenv("MQTT_PASSWORD") or sec_mqtt.get("password") or "")
    raw_tls = str(os.getenv("MQTT_USE_TLS") or sec_mqtt.get("use_tls") or "false").lower()
    use_tls = raw_tls in {"1", "true", "yes"}
    client_id = str(
        os.getenv("MQTT_CLIENT_ID") or sec_mqtt.get("client_id") or "iff-dashboard-listener"
    ).strip()

    return MqttConfig(
        broker_host=host,
        broker_port=port,
        topic=topic,
        username=username,
        password=password,
        use_tls=use_tls,
        client_id=client_id,
    )


def parse_and_validate_mqtt_payload(
    raw_payload: str | bytes,
    *,
    default_machine_id: str | None = None,
) -> dict[str, Any]:
    """Parse JSON MQTT telemetry message and validate numeric sensor bounds strictly."""
    try:
        text = raw_payload.decode("utf-8") if isinstance(raw_payload, bytes) else str(raw_payload)
        data = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as exc:
        raise MqttPayloadError(f"Malformed MQTT JSON payload: {exc}") from exc

    if not isinstance(data, dict):
        raise MqttPayloadError("MQTT payload must decode to a JSON object.")

    machine_id = str(data.get("machine_id") or default_machine_id or "").strip()
    if not machine_id:
        raise MqttPayloadError("MQTT payload missing required 'machine_id'.")

    raw_ts = data.get("timestamp")
    if raw_ts:
        try:
            ts = datetime.fromisoformat(str(raw_ts))
            ts_utc = ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)
        except ValueError as exc:
            raise MqttPayloadError(f"Invalid MQTT timestamp '{raw_ts}': {exc}") from exc
    else:
        ts_utc = datetime.now(UTC)

    parsed: dict[str, Any] = {
        "machine_id": machine_id,
        "timestamp": ts_utc,
        "device_channel": str(data.get("device_channel") or "mqtt_live").strip(),
        "source_label": "mqtt_hardware",
        "is_simulated": False,
        "failure_label": str(data.get("failure_label") or "normal").strip() or "normal",
    }

    has_any_sensor = False
    for sensor in SENSOR_COLUMNS:
        if sensor not in data or data[sensor] is None:
            parsed[sensor] = None
            continue
        try:
            fval = float(data[sensor])
        except (TypeError, ValueError) as exc:
            raise MqttPayloadError(f"Non-numeric MQTT value for '{sensor}'.") from exc
        if not math.isfinite(fval):
            raise MqttPayloadError(f"Non-finite MQTT value for '{sensor}'.")
        spec = ILLUSTRATIVE_SENSOR_RANGES[sensor]
        if not (spec.plausible_min <= fval <= spec.plausible_max):
            raise MqttPayloadError(
                f"MQTT sensor '{sensor}'={fval} outside plausible bounds "
                f"[{spec.plausible_min}, {spec.plausible_max}]."
            )
        parsed[sensor] = round(fval, 4)
        has_any_sensor = True

    if not has_any_sensor:
        raise MqttPayloadError("MQTT payload must include at least one valid sensor channel.")
    return parsed


class MqttTelemetryBridge:
    """Thread-safe optional MQTT listener using paho-mqtt with graceful offline fallback."""

    def __init__(self, config: MqttConfig | None = None, *, max_buffer: int = 500) -> None:
        self.config = config or load_mqtt_config()
        self._lock = threading.RLock()
        self._buffer: deque[dict[str, Any]] = deque(maxlen=max_buffer)
        self._error_log: deque[str] = deque(maxlen=50)
        self._client: Any = None
        self.status: str = "unconfigured" if not self.config.is_configured else "disconnected"
        self.last_error: str = ""

    @property
    def is_available(self) -> bool:
        """Return True when paho-mqtt is importable."""
        try:
            import paho.mqtt.client  # noqa: F401

            return True
        except ImportError:
            return False

    def connect(self) -> bool:
        """Connect asynchronously to MQTT broker if configured; returns False cleanly when offline."""
        if not self.config.is_configured:
            self.status = "unconfigured"
            self.last_error = "MQTT_BROKER_HOST not set; running in offline software simulation mode."
            return False
        try:
            import paho.mqtt.client as mqtt
        except ImportError:
            self.status = "unavailable"
            self.last_error = "paho-mqtt package not installed."
            return False

        try:
            client = mqtt.Client(
                callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
                client_id=self.config.client_id,
            )
            if self.config.username:
                client.username_pw_set(self.config.username, self.config.password or None)
            if self.config.use_tls:
                client.tls_set()
            client.reconnect_delay_set(min_delay=2, max_delay=30)

            def _on_connect(cl: Any, _userdata: Any, _flags: Any, rc: Any, _props: Any = None) -> None:
                with self._lock:
                    if getattr(rc, "is_failure", False):
                        self.status = "error"
                        self.last_error = f"MQTT connection rejected ({rc})."
                    else:
                        self.status = "connected"
                        self.last_error = ""
                        cl.subscribe(self.config.topic)

            def _on_disconnect(_cl: Any, _userdata: Any, _flags: Any, rc: Any, _props: Any = None) -> None:
                with self._lock:
                    self.status = "disconnected"
                    if getattr(rc, "is_failure", False):
                        self.last_error = f"Disconnected from broker ({rc})."

            def _on_message(_cl: Any, _userdata: Any, msg: Any) -> None:
                try:
                    parsed = parse_and_validate_mqtt_payload(msg.payload)
                    with self._lock:
                        self._buffer.append(parsed)
                except MqttPayloadError as exc:
                    with self._lock:
                        self._error_log.append(str(exc))

            client.on_connect = _on_connect
            client.on_disconnect = _on_disconnect
            client.on_message = _on_message
            self.status = "connecting"
            client.connect_async(self.config.broker_host, self.config.broker_port, keepalive=60)
            client.loop_start()
            self._client = client
            return True
        except Exception as exc:  # noqa: BLE001 - capture network/socket/broker init failure cleanly
            self.status = "error"
            self.last_error = str(exc)
            return False

    def disconnect(self) -> None:
        """Stop network loop and disconnect cleanly."""
        if self._client is not None:
            try:
                self._client.loop_stop()
                self._client.disconnect()
            except Exception as exc:  # noqa: BLE001 - capture network disconnect cleanup error
                self.last_error = f"Disconnect cleanup note: {exc}"
            finally:
                self._client = None
        if self.config.is_configured:
            self.status = "disconnected"

    def pop_readings(self) -> list[dict[str, Any]]:
        """Drain validated MQTT readings safely."""
        with self._lock:
            items = list(self._buffer)
            self._buffer.clear()
            return items

    def snapshot_status(self) -> dict[str, Any]:
        """Return safe status metadata for UI display without leaking credentials."""
        with self._lock:
            return {
                **self.config.safe_summary(),
                "paho_installed": self.is_available,
                "status": self.status,
                "last_error": self.last_error,
                "buffered_messages": len(self._buffer),
                "validation_errors": list(self._error_log),
            }
