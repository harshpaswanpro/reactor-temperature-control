import unittest

import numpy as np
from scipy.integrate import solve_ivp

from run import DT, MPC, PID, TC0, TC_MAX, TC_MIN, TC_STEP, TF0, X0, rates, simulate

TUNED = (3.1, 1.0, .03)        # close to the settings that tune() finds


class TestReactor(unittest.TestCase):
    def test_start_is_a_steady_state(self):
        np.testing.assert_allclose(rates(X0, TC0, TF0), [0, 0], atol=.05)

    def test_runaway_matches_a_stiff_solver(self):
        ours = simulate(None, scenario=lambda t: (350., 358.), end=10)
        ref = solve_ivp(lambda t, x: rates(x, TC0, 358.), (0, 10), X0, method="LSODA", rtol=1e-9, atol=1e-10, t_eval=np.arange(len(ours)) * DT)
        np.testing.assert_allclose(ours.temp, ref.y[1], atol=.1)

    def test_controllers_stop_the_runaway_and_reach_target(self):
        self.assertGreater(simulate(None).temp.max(), 370)
        for controller in (PID(*TUNED), MPC()):
            r = simulate(controller)
            self.assertLess(r.temp.max(), 360)
            self.assertAlmostEqual(r.temp.tail(60).mean(), 353, delta=.2)

    def test_coolant_limits_are_respected(self):
        for controller in (PID(*TUNED), PID(8, .5, .05), MPC()):
            c = simulate(controller, noise=.2).coolant
            self.assertTrue(c.between(TC_MIN, TC_MAX).all())
            self.assertLessEqual(c.diff().abs().max(), TC_STEP + 1e-9)


if __name__ == "__main__":
    unittest.main()