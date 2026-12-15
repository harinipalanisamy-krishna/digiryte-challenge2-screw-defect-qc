"""
mqtt_feed.py - subscribe to a machine's MQTT telemetry (read-only).

The machine (here: machine_publisher.py, a SIMULATED machine) publishes one
JSON message per second to a topic, for example:
  {"state": "RUNNING", "run_s": 1200.0, "down_s": 180.0, "parts": 95,
   "ideal_cycle_s": 10.0, "reason": null,
   "downtime_by_reason": {"Tool change": 180.0}, "ts": 1760000000.0}

This module listens on ONE exact topic (wildcards are refused), checks every
message, and keeps only the latest valid one.

Needs:  pip install paho-mqtt
"""

import json
import math
import threading
import time

try:
    import paho.mqtt.client as mqtt
    MQTT_AVAILABLE = True
except ImportError:  # the page shows a clear message instead of crashing
    mqtt = None
    MQTT_AVAILABLE = False

VALID_STATES = {"IDLE", "RUNNING", "STOPPED"}
MAX_PAYLOAD_BYTES = 4096
MAX_FEEDS = 3


def valid_topic(topic):
    """One exact topic only. No wildcards, no empty strings."""
    if not isinstance(topic, str):
        return False
    topic = topic.strip()
    if not topic or len(topic) > 120:
        return False
    if "#" in topic or "+" in topic or topic.startswith("$"):
        return False
    return True


def _num(x, minimum=0.0):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    if not math.isfinite(x) or x < minimum:
        return None
    return float(x)


def parse_payload(raw):
    """Return a clean dict, or None if the message is not acceptable."""
    try:
        if len(raw) > MAX_PAYLOAD_BYTES:
            return None
        data = json.loads(raw.decode("utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None

    state = data.get("state")
    run_s = _num(data.get("run_s"))
    down_s = _num(data.get("down_s"))
    parts = _num(data.get("parts"))
    ideal = _num(data.get("ideal_cycle_s"), minimum=0.1)
    if state not in VALID_STATES or None in (run_s, down_s, parts, ideal):
        return None

    reason = data.get("reason")
    reason = reason[:60] if isinstance(reason, str) else None

    by_reason = {}
    raw_map = data.get("downtime_by_reason", {})
    if isinstance(raw_map, dict):
        for k, v in list(raw_map.items())[:20]:
            v = _num(v)
            if isinstance(k, str) and v is not None:
                by_reason[k[:60]] = v

    return {
        "state": state, "run_s": run_s, "down_s": down_s, "parts": int(parts),
        "ideal_cycle_s": ideal, "reason": reason, "downtime_by_reason": by_reason,
    }


class MqttFeed:
    def __init__(self, broker, port, topic):
        self.broker, self.port, self.topic = broker, int(port), topic.strip()
        self._lock = threading.Lock()
        self._latest = None
        self._received_at = None
        self.connected = False
        self.accepted = 0
        self.rejected = 0

        try:
            self._client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)   # paho-mqtt 2.x
        except AttributeError:
            self._client = mqtt.Client()                                   # paho-mqtt 1.x
        if self.port == 8883:
            self._client.tls_set()
        self._client.on_connect = self._on_connect
        self._client.on_disconnect = self._on_disconnect
        self._client.on_message = self._on_message
        self._client.reconnect_delay_set(min_delay=1, max_delay=30)
        self._client.connect_async(self.broker, self.port, keepalive=30)
        self._client.loop_start()

    def _on_connect(self, client, userdata, flags, rc, *args):
        ok = (rc == 0) or str(rc) == "Success"
        self.connected = bool(ok)
        if ok:
            client.subscribe(self.topic, qos=0)

    def _on_disconnect(self, client, userdata, *args):
        self.connected = False

    def _on_message(self, client, userdata, msg):
        clean = parse_payload(msg.payload)
        with self._lock:
            if clean is None:
                self.rejected += 1
                return
            self.accepted += 1
            self._latest = clean
            self._received_at = time.time()

    def get(self):
        """(latest_message_or_None, seconds_since_it_arrived_or_None)"""
        with self._lock:
            if self._latest is None:
                return None, None
            return dict(self._latest), time.time() - self._received_at

    def close(self):
        try:
            self._client.loop_stop()
            self._client.disconnect()
        except Exception:
            pass


_FEEDS = {}
_FEEDS_LOCK = threading.Lock()


def get_feed(broker, port, topic):
    key = (broker.strip(), int(port), topic.strip())
    with _FEEDS_LOCK:
        if key in _FEEDS:
            return _FEEDS[key]
        while len(_FEEDS) >= MAX_FEEDS:          # do not leak background threads
            oldest = next(iter(_FEEDS))
            _FEEDS.pop(oldest).close()
        _FEEDS[key] = MqttFeed(*key)
        return _FEEDS[key]


def reset_feeds():
    with _FEEDS_LOCK:
        for f in _FEEDS.values():
            f.close()
        _FEEDS.clear()
