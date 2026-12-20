import importlib.util
import unittest
from dataclasses import replace
import numpy as np
from abi.sales import synthetic_market, simulate, linear_baseline
from abi.sales.config import BuyerPopulation, ProspectParams
from abi.sales.prospect import value
from abi.sales.meanfield import simulate_meanfield
from abi.sales.policy import prices, initial_theta
from abi.sales.calibration import encode, decode
from abi.sales.optimize import optimize


class SalesTest(unittest.TestCase):
    def setUp(self):
        self.pb=synthetic_market(24,16,seed=13)

    def test_prospect(self):
        d=np.array([-.2,0,.2])
        r=value(d,.88,2.25)
        self.assertAlmostEqual(-r[0]/r[2],2.25)
        np.testing.assert_allclose(value(d,1,1),d)

    def test_reproducibility_and_accounting(self):
        a=simulate(self.pb,seed=12);b=simulate(self.pb,seed=12)
        np.testing.assert_array_equal(a["sold_at"],b["sold_at"])
        np.testing.assert_array_equal(a["sale_price"],b["sale_price"])
        self.assertTrue(np.all(np.diff(a["sold_history"])>=0))
        self.assertEqual((a["sold_at"]>=0).sum(),a["flows"][:,0].sum())
        self.assertEqual(a["arrivals"].sum(),a["flows"].sum()+a["active_buyers"])
        self.assertAlmostEqual(a["revenue"],np.dot(a["sale_price"],self.pb.area))
        self.assertTrue(1<=a["mean_exposure"]<=self.pb.T)

    def test_budget_filter(self):
        pb=replace(self.pb,population=replace(self.pb.population,budget_median=1,budget_log_std=0))
        a=simulate(pb,seed=0)
        self.assertEqual(a["sold_share"],0)
        self.assertEqual(a["revenue"],0)
        self.assertEqual(a["mean_exposure"],pb.T)
        self.assertIsNone(a["mean_time_sold"])

    def test_matched_linear(self):
        pb=replace(self.pb,prospect=ProspectParams(alpha=1,lambda_median=1,lambda_log_std=0))
        np.testing.assert_array_equal(simulate(pb,seed=1)["sold_at"],linear_baseline(pb,seed=1)["sold_at"])

    def test_policy_discount_and_inventory(self):
        th=initial_theta()
        a=self.pb.area;l=self.pb.location
        self.assertTrue(np.all(prices(th,a,l,1.,52,1200)<prices(th,a,l,1.,0,1200)))
        self.assertTrue(np.all(prices(th,a,l,.1,0,1200)>prices(th,a,l,1.,0,1200)))

    def test_meanfield(self):
        a=simulate_meanfield(self.pb,representatives=6)
        self.assertTrue(0<=a["sold_share"]<=1)
        self.assertTrue(np.all(np.diff(a["sold_history"])>=-1e-8))
        self.assertTrue(1<=a["mean_exposure"]<=self.pb.T)
        self.assertGreater(a["revenue"],0)
        b=simulate_meanfield(self.pb,representatives=6)
        np.testing.assert_allclose(a["sold_history"],b["sold_history"])

    def test_parameter_roundtrip(self):
        np.testing.assert_allclose(encode(decode(self.pb,encode(self.pb))),encode(self.pb))

    def test_optimizer_smoke(self):
        a=optimize(self.pb,iterations=2,population=4,train_replicates=1,test_replicates=2)
        self.assertEqual(a["theta"].shape,(5,))
        self.assertTrue(np.all(np.isfinite(a["theta"])))
        self.assertTrue(0<=a["test"]["feasible_frac"]<=1)

    @unittest.skipUnless(importlib.util.find_spec("jax"),"optional JAX unavailable")
    def test_jax_parity_gradient(self):
        import jax
        import jax.numpy as jnp
        theta=jnp.asarray(initial_theta())
        a=simulate_meanfield(self.pb,theta,representatives=3,backend="jax")
        b=simulate_meanfield(self.pb,np.asarray(theta),representatives=3)
        np.testing.assert_allclose(a["sold_history"],b["sold_history"],atol=2e-5)
        grad=jax.grad(lambda x: simulate_meanfield(self.pb,x,representatives=3,backend="jax")["revenue"])(theta)
        self.assertTrue(np.all(np.isfinite(grad)))


if __name__=="__main__":
    unittest.main()
