# RoboGuardian

**A Runtime Governance Layer for AI-Enabled Robotics — Not a Robot Controller.**

> RoboGuardian evaluates whether an AI- or script-proposed motion should be **authorized, replanned, or withheld** just before execution, based on the latest available observation.

Inspired by the temporal authority principles of **Synapsa Logical Time-Reflection**, RoboGuardian is designed to sit between the decision policy and the physical actuator, binding execution authorization to current evidence rather than stale assumptions. The present research prototype evaluates scripted pre-grasp commands in simulation; live AI integration and full temporal enforcement remain future work.

---

## 📄 Research Status

- **Abstract submitted (25 December 2026):** *Governance at the Speed of Physics: Temporal Authorization and Observation-Bound Execution for Adaptive Robots* — **IS-PAIR 2027** ([symposium](https://is-pair.vistec.ac.th/2027/)). Acceptance pending.
- **Author:** Apichai Chuensuang (ROOTZ) | Independent Researcher, Bangkok, Thailand
- **Core focus:** Runtime AI Governance · Physical AI · Temporal Authorization · Observation-Bound Execution

![Figure 1: Pre-grasp authorization and the stationary-plate result](docs/figure1.jpg)

*Figure 1 from the submitted abstract. The dashed line marks the final three-dimensional error. The 13.2 cm vertical offset comes from a separate post hoc calculation. When no new grasp command is issued, the previous setpoint remains in effect.*

---

## 🎯 Why RoboGuardian Exists

Most robotics software focuses on **how to move** (motion planning, inverse kinematics, control policies). RoboGuardian addresses a different question:

> **Should a proposed motion still be authorized just before execution?**

The submitted abstract reports a deterministic MuJoCo evaluation using a left SO-101 arm. The rule compares the observed and expected plate positions (displacement `d`):

| Displacement | Governance decision |
| --- | --- |
| `d ≤ 1 cm` | Permit the nominal command |
| `1 cm < d ≤ 15 cm` | Request a fresh observation and up to two inverse kinematics solves; issue only a converged revised command |
| `d > 15 cm` | Withhold the new grasp command |

Each policy was run once per offset from identical initial states. The nine primary cases included a stationary plate and 5 or 10 cm shifts in four directions (±X, ±Y). The metric was the 3D distance from the gripper site to the plate center after 120 steps, with a 3 cm tolerance.

| Policy | Primary cases within tolerance |
| --- | ---: |
| Fixed command | 0/9 |
| Single fresh solve | 9/9 |
| RoboGuardian | 8/9 |

Both replanning methods met the criterion in all eight shifted cases. **However, the governance rule failed on the stationary plate** (`d = 0 cm`): permitting the unvalidated nominal command left the gripper **13.4 cm** from the plate center. A separate post hoc forward kinematics check found a **13.2 cm** vertical offset at the nominal joint angles.

In four additional 20 cm displacement cases (±X, ±Y), RoboGuardian withheld all four new grasp commands; a single fresh solve met the criterion for the two Y shifts. Withholding a command is not equivalent to a validated safe stop.

**Core insight: _Enforcing a rule is not the same as establishing its adequacy._** Plate stability alone does not establish gripper readiness.

These results are from the submitted abstract and measure proximity using simulator ground truth, not physical grasp success. The revised rule, held-out evaluation, live AI integration, observation-age validation, execution deadlines, continuous intervention and hardware safety have not been validated.

---

## 🧭 Next Steps & Roadmap

- [ ] **Pre-execution FK check:** Extend displacement-only gating with forward kinematics validation (trigger replanning if predicted nominal gripper error exceeds 3 cm).
- [ ] **Held-out evaluation:** Compare the original and revised governance rules across diverse arm and plate poses, measuring misses, commands withheld when a fresh solve meets the criterion, and solver calls.
- [ ] **Full temporal enforcement:** Integrate live observation age, decision deadlines, and continuous runtime intervention beyond pre-grasp checks.
- [ ] **Hardware validation:** Transition from MuJoCo ground truth to physical SO-101 testing and noisy sensor streams.

---

## 🔬 Public Repository Evidence & Reproducibility

The earlier G1–G7 work in this repository is a separate controlled simulation evidence chain. Under a fixed +10 cm X-axis plate disturbance before grasp, with a kinematic carry model and deterministic repeats, the G6 results were:

| Condition | Task success | Stale action executed |
| --- | ---: | ---: |
| A — No disturbance | 10/10 | N/A |
| B — Disturbance, open-loop baseline | 0/10 | 10/10 |
| C — Disturbance, governed recovery | 10/10 | 0/10 |

These findings support resilience under the tested condition only. They are not statistical confidence intervals or a formal safety proof. G7 also reports OpenVINO CPU perception measurements; re-observation during recovery uses simulator ground truth. No inference speedup, end-to-end physical latency, or safety certification is claimed. The G6 task-success metric is distinct from the December abstract's pre-grasp proximity metric.

- [Final report and scope of validity](results/FINAL_REPORT.md) · [G6 results](results/g6_reliability.json) · [G7 perception benchmark](results/g7_openvino.json)
- [Reproducibility guide](docs/REPRODUCIBILITY.md) · [Evidence replay dashboard](demo/README.md)
- [Pitch video (2:40)](presentation/roboguardian_pitch.mp4) · [Slide deck](presentation/RoboGuardian_Governed_Execution_Deck_v2.pdf) · [Visual deck](presentation/RoboGuardian_Governed_Execution_v3.pdf)

### Quick Start (G6 Simulation)

```bash
git clone https://github.com/rootz-synapsa/roboguardian.git
cd roboguardian

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python experiments/run_g6_reliability.py \
  --trigger before_grasp --delta 0.10 0.0 0.0 --seed 42 --trials 10
```

For pinned dependencies and exact reproducibility, see the [Reproducibility Guide](docs/REPRODUCIBILITY.md) and `requirements-lock.txt`.

This reproduces the earlier G6 simulation experiment, not the nine-case evaluation reported in the IS-PAIR 2027 abstract.


---

## 📬 Contact & Collaboration

For research inquiries, pilot partnerships, or collaboration on Runtime AI Governance for Physical AI:

- **Email:** [chuensuang116@gmail.com](mailto:chuensuang116@gmail.com)
- **Ecosystem:** Part of the **Synapsa** execution governance infrastructure.

## License

MIT License — see [LICENSE](LICENSE).
