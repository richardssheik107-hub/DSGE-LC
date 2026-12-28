from unittest import TestCase

from scripts.lc_evidence import dispatch_exposure_market as run


class IndependentCriteria(TestCase):
    def test_success_is_not_inherited_from_one_score(self):
        data=dict(pricing=dict(D={'all':{'score':{'rmse':.04}}},
                               candidate={'all':{'score':{'rmse':.039}}},
                               zero={'all':{'rmse':.036}}),
                  balance={'current':{'build':{'candidate':{'mae':.072},'D':{'mae':.071}}}},
                  market={a:{'joint_close':0} for a in run.ARMS})
        expected=dict(less_than_D=True,less_than_zero=False,lower_build_error=False,joint_close_gain=False)
        self.assertEqual(run.compare(data),expected)

    def test_signed_exception_is_not_a_pass(self):
        run.prior.audit(dict(error='FloatingPointError',passed=False),2)
        with self.assertRaises(ValueError):
            run.prior.audit(dict(error='FloatingPointError',passed=True),2)
