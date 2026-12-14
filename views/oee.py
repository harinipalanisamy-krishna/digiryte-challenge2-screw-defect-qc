"""
views/oee.py - the "OEE" page: a SIMULATED OEE calculator.

Total and good parts come from this session's real inspection results
(same source as the Dashboard). Planned time, downtime and ideal cycle
time are typed in by the user, because BoltGuard is not connected to
real machine signals. So this is a calculator / demo, NOT machine capture.

OEE = Availability x Performance x Quality
  Availability = run time / planned time
  Performance  = (ideal cycle time x total parts) / run time
  Quality      = good parts / total parts
"""

import streamlit as st

from common import (
    inject_global_styles,
    render_page_header,
    render_sidebar,
    init_session_state,
    session_summary,
)

inject_global_styles()
init_session_state()
render_sidebar()

render_page_header(
    tag="⚙️ Simulated OEE Calculator",
    title="OEE",
    subtitle="Overall Equipment Effectiveness from your inspection results plus "
             "manually entered production figures.",
)

st.warning(
    "**Simulated OEE calculator. Not connected to real machine signals.** "
    "Planned time, downtime and ideal cycle time are entered manually. "
    "Total and good parts come from this session's inspections."
)

total, good_count, defective_count, defect_rate = session_summary()

st.markdown("### Parts from inspections")
p1, p2, p3 = st.columns(3)
p1.metric("Total parts", total)
p2.metric("Good parts", good_count)
p3.metric("Defective parts", defective_count)

st.markdown("---")
st.markdown("### Production inputs (manual)")

i1, i2, i3 = st.columns(3)
with i1:
    planned_min = st.number_input(
        "Planned production time (min)", min_value=1.0, value=60.0, step=5.0
    )
with i2:
    downtime_min = st.number_input(
        "Downtime (min)", min_value=0.0, value=5.0, step=1.0
    )
with i3:
    ideal_cycle_s = st.number_input(
        "Ideal cycle time (sec / part)", min_value=0.1, value=10.0, step=0.5
    )

st.markdown("---")

if downtime_min >= planned_min:
    st.error("Downtime must be less than planned production time.")
elif total == 0:
    st.info("No inspections yet this session. Go to the **Inspect** page, "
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
        st.caption(
            "Performance was capped at 100%: the parts inspected are more than "
            "the ideal cycle time allows in the run time. Check your inputs."
        )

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

st.markdown(
    '<div class="footer-tag">BOLTGUARD AI · SIMULATED OEE · MANUAL INPUTS</div>',
    unsafe_allow_html=True,
)
