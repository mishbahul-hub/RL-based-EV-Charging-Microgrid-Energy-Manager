"""Message transports with one tiny interface: publish(topic, text) and subscribe(topic, callback).

* MqttBus  - real MQTT through a broker (Mosquitto), using paho-mqtt.
* LocalBus - in-process, synchronous; used by tests and the --local demo mode.
"""
from __future__ import annotations

import threading
from collections import defaultdict
from typing import Callable

Callback = Callable[[str, str], None]


class LocalBus:
    def __init__(self):
        self._subs: dict[str, list[Callback]] = defaultdict(list)
        self._lock = threading.Lock()

    def subscribe(self, topic: str, callback: Callback) -> None:
        with self._lock:
            self._subs[topic].append(callback)

    def publish(self, topic: str, payload: str) -> None:
        with self._lock:
            subs = list(self._subs[topic])
        for cb in subs:
            cb(topic, payload)

    def close(self) -> None:
        pass


class MqttBus:
    def __init__(self, host: str = "localhost", port: int = 1883, client_id: str = ""):
        import paho.mqtt.client as mqtt

        self._subs: dict[str, list[Callback]] = defaultdict(list)
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
        self.client.on_message = self._on_message
        self.client.on_connect = self._on_connect
        self.client.connect(host, port, keepalive=30)
        self.client.loop_start()

    def _on_connect(self, client, userdata, flags, reason_code, properties):
        for topic in self._subs:  # re-subscribe after a reconnect
            client.subscribe(topic, qos=0)

    def _on_message(self, client, userdata, msg):
        text = msg.payload.decode()
        for cb in list(self._subs.get(msg.topic, [])):
            cb(msg.topic, text)

    def subscribe(self, topic: str, callback: Callback) -> None:
        self._subs[topic].append(callback)
        self.client.subscribe(topic, qos=0)

    def publish(self, topic: str, payload: str) -> None:
        self.client.publish(topic, payload, qos=0)

    def close(self) -> None:
        self.client.loop_stop()
        self.client.disconnect()
