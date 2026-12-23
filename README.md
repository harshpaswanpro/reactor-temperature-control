# Reactor Temperature Control: PID and MPC

`Python · SciPy · process control · dynamic simulation`

An exothermic reactor can run away when its feed gets hotter. **Which controller holds it steady, and which still works when the plant is not quite as expected?**

![Demo](assets/demo.gif)

*Feed becomes 8 K hotter at 2 minutes, and the target rises by 3 K at 16 minutes.*

> Results come from a mathematical model, not from a real plant.

## What I found

- **Without control the reactor reaches 466.0 K**, 116 K above target, and keeps cycling.
- A tuned PID controller limits the upset to 1.55 K. **Adding feedforward cuts that to 0.13 K.**
- **Predictive control has the lowest total error**: 1.72 K·min against 4.14 for PID and 3.05 with feedforward.
- With cooling up to 15% weaker or stronger than expected, the worst upset is **0.59 K for predictive control**, 1.35 K with feedforward and 2.63 K for PID.

## Results

### Why control is needed

![Why control is needed](assets/1_no_control.png)

A small rise in feed temperature sets off repeated runaways. More heat speeds the reaction, which makes more heat.

### Three controllers

![Three controllers](assets/2_controllers.png)

Feedforward acts on the feed temperature before the reactor heats up. Predictive control also handles the target change without overshoot. The two PID lines overlap after 16 minutes because the feed no longer changes.

### Scores

![Scores](assets/3_scores.png)

The last panel is the worst of 25 runs with different cooling strength and sensor noise.

## How it works

1. **Model the plant.** Mass and energy balances for a stirred-tank reactor with standard textbook values. The operating point is unstable.
2. **Add real-world limits.** Sensor noise, a coolant range of 280 to 320 K, and at most 2 K of coolant change per step.
3. **Tune PID.** An optimiser finds gain 3.14, integral time 1.0 min and derivative time 0.03 min. The integral pauses when the coolant is at a limit.
4. **Add feedforward** from an energy balance on the feed.
5. **Build predictive control.** A linear model looks 0.75 minutes ahead and picks the best coolant moves within the limits. Forecast errors are used to correct for unknown cooling changes.

## Run it

Needs Python 3.11 or newer. It takes about a minute.

```bash
pip install -r requirements.txt
python run.py            # rebuilds every chart and result
python test_project.py   # runs the checks
```

## Checks

- The simulated runaway matches SciPy's stiff solver within 0.1 K
- The starting point is a true steady state
- Both controllers prevent runaway and reach the target
- Coolant limits are never broken

## Limits and assumptions

- The predictive controller is given the concentration directly. A real plant would need to estimate it.
- PID was tuned on this scenario, so other upsets could change the ranking.
- Aggressive PID gains lose this reactor, because coolant can only change by 2 K per step.
- **A lesson from building it:** the first version looked 2 minutes ahead and lost control when cooling differed from the model. In an unstable process, small model errors grow quickly, so a shorter horizon was safer.

## Files

| File | What it holds |
|---|---|
| `run.py` | Data, analysis and charts |
| `style.py` | Chart style |
| `test_project.py` | Automated checks |
| `assets/` | Charts and demo |
| `results/` | Tables and `metrics.json`, the source of every number above |
