"""
machine_publisher.py - run this on your LAPTOP. It is a SIMULATED machine that
publishes its status over MQTT once per second. BoltGuard's OEE page
(MQTT mode) subscribes to the same topic.

Example:
  pip install paho-mqtt
  python machine_publisher.py --topic boltguard-harini-4821/machine1/telemetry

Use your own unique topic name: public brokers are open to everyone, so do
not publish anything private. Stop with Ctrl+C.
"""

import argparse
import json
import time

import paho.mqtt.client as mqtt

from machine_sim import SimMachine


def make_client():
    try:
        return mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)   # paho-mqtt 2.x
    except AttributeError:
        return mqtt.Client()                                   # paho-mqtt 1.x


def main():
    ap = argparse.ArgumentParser(description="Simulated machine -> MQTT")
    ap.add_argument("--topic", required=True, help="unique topic, e.g. boltguard-yourname-1234/machine1/telemetry")
    ap.add_argument("--broker", default="broker.hivemq.com")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--speed", type=float, default=60.0, help="sim seconds per real second (60 = 1 min per sec)")
    ap.add_argument("--ideal", type=float, default=10.0, help="ideal cycle time, sec per part")
    ap.add_argument("--slowdown", type=float, default=1.15, help="actual cycle = ideal x this (>=1)")
    args = ap.parse_args()

    if any(c in args.topic for c in "#+"):
        raise SystemExit("Topic must not contain # or + wildcards.")

    machine = SimMachine(ideal_cycle_s=args.ideal, slowdown=args.slowdown,
                         speed=args.speed, auto_events=True)
    machine.start()

    client = make_client()
    if args.port == 8883:
        client.tls_set()
    client.connect(args.broker, args.port, keepalive=30)
    client.loop_start()
    print(f"Publishing simulated machine to {args.broker}:{args.port}  topic={args.topic}")
    print("Press Ctrl+C to stop.")

    try:
        while True:
            machine.tick()
            snap = machine.snapshot()
            client.publish(args.topic, json.dumps(snap), qos=0)
            print(f"{snap['state']:8s} parts={snap['parts']:4d} "
                  f"run={snap['run_s']/60:6.1f}min down={snap['down_s']/60:5.1f}min "
                  f"reason={snap['reason']}")
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    main()
