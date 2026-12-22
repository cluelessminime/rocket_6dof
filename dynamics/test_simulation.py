"""Run with python -m unittest from this directory."""
import unittest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from main import initial_state, simulate
from config import load_config
from dynamics import state_derivative
from visualizer import visualize_trajectory, _enu_to_ecef, _body_to_ecef
from thrust import thrust


class IntegrationTest(unittest.TestCase):
    def test_driver(self):
        c = load_config()
        c['simulation'].update(t_end=0.025, dt=0.01)
        site = c['launch_site']
        enu = _enu_to_ecef(site['latitude'], site['longitude'])
        c['initial_conditions'].update(orientation=[0.0]*3, velocity=[0.0]*3)
        y = initial_state(c)
        np.testing.assert_allclose(_body_to_ecef(y[6:10]), enu, atol=1e-12)
        with np.errstate(all='raise'):
            for speed in [0., 10.]:
                y[3:6] = speed * enu[:, 2]
                self.assertTrue(np.isfinite(state_derivative(0., y, c)).all())
        t, y = simulate(c)
        np.testing.assert_allclose(t, [0., .01, .02, .025])
        np.testing.assert_allclose(np.linalg.norm(y[:,6:10],axis=1),1.,atol=1e-12)
        fig, slider = visualize_trajectory(t,y,c,show=False)
        slider.set_val(len(t)-1)
        fig.canvas.draw()
        plt.close(fig)

    def test_thrust_endpoints(self):
        self.assertEqual(thrust(110,100,101325,0),110)
        self.assertEqual(thrust(110,100,101325,101325),100)
