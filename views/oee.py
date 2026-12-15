"""
views/oee.py - the "OEE" page. Everything here is SIMULATED / calculator-only.

Three modes:
  1. Manual inputs      - type planned time, downtime, ideal cycle time.
  2. Simulated machine  - a machine built into this app (machine_sim.py).
  3. MQTT live feed     - a simulated machine publishing over MQTT
                          (machine_publisher.py on your laptop).

In every mode QUALITY comes from the app's real inspection results
(good / total). Availability and Performance come from the manual inputs
or from the simulated machine. BoltGuard is NOT connected to a real machine.

OEE = Availability x Performance x Quality
  Availability = run time / (run time + downtime)
  Performance  = (ideal cycle time x parts made) / run time   (capped at 100%)
  Quality      = good parts / total inspected parts
"""

import time

import pandas as pd
import streamlit as st

from common import (
    inject_global_styles,
    render_page_header,
    render_sidebar,
    init_session_state,
    session_summary,
)
from machine_sim import SimMachine, REASONS
from mqtt_feed import MQTT_AVAILABLE, valid_topic, get_feed, reset_feeds

inject_global_styles()
init_session_state()
render_sidebar()

render_page_header(
    tag="⚙️ Simulated OEE",
    title="OEE",
    subtitle="Overall Equipment Effectiveness from real inspection results plus "
             "manual or simulated production data.",
)

total, good_count, defective_count, defect_rate = session_summary()

# ---------------------------------------------------------------------------
# Message boxes with their OWN colours (dark box, light text), so they stay
# readable whatever the global CSS or the browser theme does.
# ---------------------------------------------------------------------------
_CALLOUT = {
    "warn":  ("#2b2312", "rgba(245,166,35,0.55)", "#f4f4f6"),
    "info":  ("#10252e", "rgba(34,211,238,0.45)", "#f4f4f6"),
    "error": ("#2e1515", "rgba(239,68,68,0.55)", "#f4f4f6"),
}


def callout(kind, text):
    import html as _html
    import re as _re
    bg, border, fg = _CALLOUT[kind]
    t = _html.escape(text)
    t = _re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = _re.sub(r"`(.+?)`", r'<code style="color:#22d3ee;background:rgba(255,255,255,0.08);'
                            r'padding:1px 5px;border-radius:4px;">\1</code>', t)
    st.markdown(
        f'<div style="background:{bg};color:{fg};border:1px solid {border};'
        f'border-left:5px solid {border};border-radius:10px;padding:0.8rem 1rem;'
        f'margin:0.4rem 0 0.8rem 0;line-height:1.5;">{t}</div>',
        unsafe_allow_html=True,
    )


STATE_BADGE = {"RUNNING": "🟢 RUNNING", "STOPPED": "🔴 STOPPED", "IDLE": "⚪ NOT STARTED"}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def live(fn, seconds=2):
    """Auto-refresh a panel every few seconds when this Streamlit supports it."""
    if hasattr(st, "fragment"):
        return st.fragment(run_every=seconds)(fn)
    return fn


def render_pareto(by_reason):
    st.markdown("#### Downtime by reason (Pareto)")
    if not by_reason or sum(by_reason.values()) <= 0:
        st.caption("No downtime recorded yet.")
        return
    df = pd.DataFrame(
        sorted(by_reason.items(), key=lambda kv: kv[1], reverse=True),
        columns=["Reason", "Seconds"],
    )
    df["Minutes"] = (df["Seconds"] / 60.0).round(1)
    df["Cumulative %"] = (df["Seconds"].cumsum() / df["Seconds"].sum() * 100).round(1)
    try:
        import altair as alt
        order = list(df["Reason"])
        bars = alt.Chart(df).mark_bar().encode(
            x=alt.X("Reason:N", sort=order, title=None, axis=alt.Axis(labelAngle=-30)),
            y=alt.Y("Minutes:Q", title="Downtime (min)"),
            tooltip=["Reason", "Minutes", "Cumulative %"],
        )
        line = alt.Chart(df).mark_line(point=True, color="#ff8a4c").encode(
            x=alt.X("Reason:N", sort=order),
            y=alt.Y("Cumulative %:Q", scale=alt.Scale(domain=[0, 100]), title="Cumulative %"),
        )
        st.altair_chart(alt.layer(bars, line).resolve_scale(y="independent"))
    except Exception:
        st.bar_chart(df.set_index("Reason")["Minutes"])
    top = df.iloc[0]
    st.caption(f"Biggest loss: **{top['Reason']}** ({top['Minutes']} min, "
               f"{top['Seconds'] / df['Seconds'].sum() * 100:.0f}% of all downtime).")


def render_oee_panel(snap, good, total_parts, source_label):
    """Shared A x P x Q display for the simulated-machine and MQTT modes."""
    run_s, down_s = snap["run_s"], snap["down_s"]
    planned_s = run_s + down_s
    st.markdown(f"**Machine status:** {STATE_BADGE.get(snap['state'], snap['state'])}"
                + (f" — {snap['reason']}" if snap.get("reason") else "")
                + f"  ·  source: {source_label}")

    if planned_s <= 0:
        callout("info", "The machine has not produced any time yet.")
        return

    availability = run_s / planned_s
    raw_perf = (snap["ideal_cycle_s"] * snap["parts"]) / run_s if run_s > 0 else 0.0
    performance = min(raw_perf, 1.0)
    quality = (good / total_parts) if total_parts > 0 else None
    oee = availability * performance * quality if quality is not None else None

    t1, t2, t3 = st.columns(3)
    t1.metric("Run time", f"{run_s / 60:.1f} min")
    t2.metric("Downtime", f"{down_s / 60:.1f} min")
    t3.metric("Parts made (machine)", snap["parts"])

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Availability", f"{availability * 100:.1f}%")
    r2.metric("Performance", f"{performance * 100:.1f}%")
    r3.metric("Quality (real inspections)", f"{quality * 100:.1f}%" if quality is not None else "—")
    r4.metric("OEE", f"{oee * 100:.1f}%" if oee is not None else "—")

    if oee is not None:
        st.progress(min(max(oee, 0.0), 1.0))
    else:
        callout("info", "Quality needs real inspections. Go to the **Inspect** page, inspect a few "
                "screws, then come back.")

    with st.expander("How this is calculated"):
        q_text = (f"{good} ÷ {total_parts} = **{quality * 100:.1f}%**"
                  if quality is not None else "not available yet")
        st.markdown(
            f"""
- **Availability** = run ÷ (run + downtime) = {run_s / 60:.1f} ÷ {planned_s / 60:.1f} min = **{availability * 100:.1f}%**
- **Performance** = (ideal cycle × machine parts) ÷ run time
  = ({snap['ideal_cycle_s']:.1f} s × {snap['parts']}) ÷ {run_s:.0f} s = **{performance * 100:.1f}%**
- **Quality** = good ÷ total inspected = {q_text}
- **OEE** = A × P × Q
            """
        )
    render_pareto(snap.get("downtime_by_reason", {}))


# ---------------------------------------------------------------------------
# page body
# ---------------------------------------------------------------------------
mode = st.radio(
    "Mode",
    ["Manual inputs", "Simulated machine (built in)", "MQTT live feed"],
    horizontal=True,
)

if mode == "Manual inputs":
    callout("warn", 
        "**Simulated OEE calculator. Not connected to real machine signals.** "
        "Planned time, downtime and ideal cycle time are entered manually. "
        "Total and good parts come from this session's inspections."
    )
elif mode == "Simulated machine (built in)":
    callout("warn", 
        "**Simulated machine, built into this app. Not a real machine.** "
        "Availability and Performance come from the simulated machine. "
        "Quality comes from real inspection results."
    )
else:
    callout("warn", 
        "**Simulated machine publishing over MQTT. Not a real machine.** "
        "Availability and Performance come from the MQTT messages. "
        "Quality comes from real inspection results."
    )

st.markdown("### Parts from inspections (real)")
p1, p2, p3 = st.columns(3)
p1.metric("Total inspected", total)
p2.metric("Good", good_count)
p3.metric("Defective", defective_count)
st.markdown("---")

# ============================ MODE 1: manual =================================
if mode == "Manual inputs":
    st.markdown("### Production inputs (manual)")
    i1, i2, i3 = st.columns(3)
    with i1:
        planned_min = st.number_input("Planned production time (min)", min_value=1.0, value=60.0, step=5.0)
    with i2:
        downtime_min = st.number_input("Downtime (min)", min_value=0.0, value=5.0, step=1.0)
    with i3:
        ideal_cycle_s = st.number_input("Ideal cycle time (sec / part)", min_value=0.1, value=10.0, step=0.5)
    st.markdown("---")

    if downtime_min >= planned_min:
        callout("error", "Downtime must be less than planned production time.")
    elif total == 0:
        callout("info", "No inspections yet this session. Go to the **Inspect** page, "
                "inspect some screws, then come back to see OEE.")
    else:
        run_min = planned_min - downtime_min
        run_s = run_min * 60.0
        availability = run_min / planned_min
        raw_performance = (ideal_cycle_s * total) / run_s
        performance = min(raw_performance, 1.0)
        quality = good_count / total
        oee = availability * performance * quality

        st.markdown("### Results")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Availability", f"{availability * 100:.1f}%")
        r2.metric("Performance", f"{performance * 100:.1f}%")
        r3.metric("Quality", f"{quality * 100:.1f}%")
        r4.metric("OEE", f"{oee * 100:.1f}%")
        st.progress(min(max(oee, 0.0), 1.0))

        if raw_performance > 1.0:
            st.caption("Performance was capped at 100%: the parts inspected are more than "
                       "the ideal cycle time allows in the run time. Check your inputs.")

        with st.expander("How this is calculated"):
            st.markdown(
                f"""
- **Run time** = planned − downtime = {planned_min:.1f} − {downtime_min:.1f} = **{run_min:.1f} min**
- **Availability** = run time ÷ planned time = **{availability * 100:.1f}%**
- **Performance** = (ideal cycle time × total parts) ÷ run time
  = ({ideal_cycle_s:.1f} s × {total}) ÷ {run_s:.0f} s = **{performance * 100:.1f}%**
- **Quality** = good ÷ total = {good_count} ÷ {total} = **{quality * 100:.1f}%**
- **OEE** = {availability * 100:.1f}% × {performance * 100:.1f}% × {quality * 100:.1f}% = **{oee * 100:.1f}%**
                """
            )

# ======================= MODE 2: built-in simulated machine ==================
elif mode == "Simulated machine (built in)":
    if "sim_machine" not in st.session_state:
        st.session_state.sim_machine = SimMachine()
    m = st.session_state.sim_machine

    st.markdown("### Machine settings")
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        ideal = st.number_input("Ideal cycle time (sec / part)", min_value=0.1,
                                value=float(m.ideal_cycle_s), step=0.5, key="sim_ideal")
    with s2:
        slow = st.slider("Slowdown (actual ÷ ideal cycle)", 1.0, 2.0,
                         float(m.slowdown), 0.05, key="sim_slow",
                         help="1.0 = machine runs at its ideal speed. 1.2 = 20% slower.")
    with s3:
        speeds = {"1× (real time)": 1.0, "10×": 10.0, "60× (1 sec = 1 min)": 60.0, "300×": 300.0}
        labels = list(speeds)
        current = next((k for k, v in speeds.items() if v == m.speed), "60× (1 sec = 1 min)")
        speed_label = st.selectbox("Simulation speed", labels, index=labels.index(current), key="sim_speed")
    with s4:
        auto = st.checkbox("Random stops (auto)", value=m.auto_events, key="sim_auto",
                           help="The machine stops by itself now and then, with random reasons.")
    m.configure(ideal_cycle_s=ideal, slowdown=slow, speed=speeds[speed_label], auto_events=auto)

    st.markdown("### Controls")
    b1, b2, b3, b4 = st.columns([1, 2, 1, 1])
    changed = False
    if b1.button("▶ Start", disabled=m.state != "IDLE"):
        m.start()
        changed = True
    with b2:
        c_reason, c_btn = st.columns([2, 1])
        stop_reason = c_reason.selectbox("Stop reason", REASONS, label_visibility="collapsed", key="sim_reason")
        if c_btn.button("⏸ Stop", disabled=m.state != "RUNNING"):
            m.stop(stop_reason)
            changed = True
    if b3.button("⏵ Resume", disabled=m.state != "STOPPED"):
        m.resume()
        changed = True
    if b4.button("🔄 Reset"):
        m.reset()
        changed = True
    if changed:
        st.rerun()

    if not hasattr(st, "fragment"):
        st.caption("Your Streamlit version has no auto-refresh. Press any button to update the numbers.")
    st.caption("While this page is open the simulation keeps running. If the page is closed or "
               "idle for a long time, the simulation pauses and continues when you return.")
    st.markdown("---")

    def sim_panel(good, total_parts):
        mm = st.session_state.sim_machine
        mm.tick()
        render_oee_panel(mm.snapshot(), good, total_parts, "built-in simulated machine")

    live(sim_panel)(good_count, total)

# ============================ MODE 3: MQTT ===================================
else:
    st.markdown("### MQTT connection")
    if not MQTT_AVAILABLE:
        callout("error", "The `paho-mqtt` package is not installed. Add `paho-mqtt` to requirements.txt, "
                 "then redeploy or run `pip install paho-mqtt`.")
        st.stop()

    q1, q2, q3 = st.columns([2, 1, 3])
    broker = q1.text_input("Broker", value="broker.hivemq.com")
    port = q2.number_input("Port", min_value=1, max_value=65535, value=1883, step=1)
    topic = q3.text_input("Topic (exact, no # or +)", value="",
                          placeholder="boltguard-yourname-4821/machine1/telemetry")

    st.caption("Public brokers are open and unencrypted. Use a unique topic name and never send "
               "private data. On your laptop run: "
               "`python machine_publisher.py --topic <same topic>`")

    if st.button("Disconnect all feeds"):
        reset_feeds()
        st.rerun()
    st.markdown("---")

    if not topic.strip():
        callout("info", "Enter the topic that your `machine_publisher.py` is publishing to.")
    elif not valid_topic(topic):
        callout("error", "Invalid topic. Use one exact topic name: no `#`, no `+`, not empty.")
    elif not broker.strip():
        callout("error", "Enter a broker address.")
    else:
        feed = get_feed(broker, int(port), topic)

        def mqtt_panel(good, total_parts, broker_, port_, topic_):
            f = get_feed(broker_, port_, topic_)
            snap, age = f.get()
            status = "🟢 connected" if f.connected else "🟠 connecting…"
            st.caption(f"Broker: {status} · messages accepted: {f.accepted} · rejected: {f.rejected}")
            if snap is None:
                callout("info", "Connected, waiting for the first message. Is `machine_publisher.py` "
                        "running with the same topic?" if f.connected
                        else "Connecting to the broker…")
                return
            if age is not None and age > 15:
                callout("warn", f"No new message for {age:.0f} s. The numbers below are the last values received.")
            render_oee_panel(snap, good, total_parts, f"MQTT · {topic_}")

        if not hasattr(st, "fragment"):
            st.caption("Your Streamlit version has no auto-refresh. Press any button to update the numbers.")
        live(mqtt_panel)(good_count, total, broker.strip(), int(port), topic.strip())

st.markdown(
    '<div class="footer-tag">BOLTGUARD AI · SIMULATED OEE · QUALITY FROM REAL INSPECTIONS</div>',
    unsafe_allow_html=True,
)
