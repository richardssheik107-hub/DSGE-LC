"""Portable #504 ledger and disclosure logic on synthetic cases only."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.lc_evidence import delivery_resource_check as c


def result(open_status='contradicted',initial_status='contradicted'):
    reasons = {'compatible':'necessary_only','ambiguous':'numeric_precision',
               'contradicted':'resource_shortfall'}
    trial = {}
    for name in c.BRANCHES:
        status = dict(negative_open=open_status,initial=initial_status).get(name,'contradicted')
        trial[name] = dict(status=status,reason=reasons[status])
    out = dict(branches=trial,consumption=[.45,.16,.11,.2])
    for prefix,options in c.UNIONS.items():
        found = {trial[key]['status'] for key in options}
        out[prefix+'status'] = next(k for k in ('compatible','ambiguous','contradicted') if k in found)
        out[prefix+'reason'] = 'alternative_news' if len(found)>1 else reasons[next(iter(found))]
    return out


def pair(z):
    common = dict(ix='1',mode='free',month='private month',outcome='complete')
    before = dict(common,plan='0',portfolio='0',**dict.fromkeys(c.SIGNED,'compatible'))
    after = dict(common,evidence=json.dumps(z),**{k:z[k] for k in c.STATUSES})
    return before,after


class ResourceDisclosureTests(unittest.TestCase):
    def test_registered_exclusion_is_not_an_open_history_exclusion(self):
        info = c.summary([pair(result('compatible')),pair(result('ambiguous')),
                          pair(result(initial_status='compatible')),pair(result())])
        main = info['all_signed']
        self.assertEqual(main['previous_compatible'],4)
        self.assertEqual(main['signed_exclusions'],4)
        self.assertEqual(main['registered_exclusions'],3)
        self.assertEqual(main['added_exclusions'],1)
        self.assertEqual(main['registered_to_open_compatible'],1)
        self.assertEqual(main['initialization_compatible_after_signed_exclusion'],1)
        self.assertEqual(info['reasons']['negative_open']['numeric_precision'],1)
        self.assertNotIn('private month',json.dumps(info))
        self.assertNotIn('consumption',json.dumps(info))

    def test_keep_old_failures_and_denominators_separate(self):
        assigned = pair(result())
        assigned[0]['plan'] = '1'
        prior = pair(result())
        prior[0]['collateral'] = 'contradicted'
        history = pair(result())
        history[0]['history'] = 'ambiguous'
        info = c.summary([assigned,prior,history])
        self.assertEqual(info['status']['contradicted'],3)
        self.assertEqual(info['all_signed']['added_exclusions'],2)
        self.assertEqual(info['prior_failed']['added_exclusions'],1)
        self.assertEqual(info['prior_compatible']['added_exclusions'],1)
        self.assertEqual(info['after_prior_and_signed_history']['signed_exclusions'],0)

    def test_no_test_for_missing_support_or_unavailable_prerequisites(self):
        t = SimpleNamespace(ix=1,mode='near')
        item = t,c.old.MONTHS[0],None,None
        prev = {k:str(v) for k,v in c.old.inspect(489,*item).items()}
        new = c.inspect(489,item,prev)
        skip = dict(branches={})
        for prefix in c.UNIONS:
            skip[prefix+'status'] = 'ineligible'
            skip[prefix+'reason'] = 'stock_corner'
        info = c.summary([(prev,new),pair(skip)])
        self.assertEqual(info['outcomes']['missing_pair'],1)
        self.assertEqual(info['status']['ineligible'],1)
        self.assertEqual(info['all_signed']['added_exclusions'],0)
        self.assertTrue(all(not x for x in info['branch_status'].values()))
        with self.assertRaises(ValueError):
            c.inspect(489,item,dict(prev,detail='different result'))

    def test_wrong_alternative_or_incomplete_replay_is_rejected(self):
        invalid = result('compatible')
        invalid['status'] = 'contradicted'
        with self.assertRaises(ValueError):
            c.verify(invalid)
        invalid = result()
        del invalid['branches']['positive_open']
        with self.assertRaises(ValueError):
            c.verify(invalid)
        with patch.object(c,'ledger',return_value=(dict.fromkeys(c.old.KEYS),{})):
            with self.assertRaises(ValueError):
                c.run(495,'A',[],'unused','unused')

    def test_old_table_is_replayed_before_resource_evaluation(self):
        original,later = pair(result())
        original.update(support='state hash',evidence=json.dumps({'reverse':{'bond_price':.97}}))
        item = SimpleNamespace(ix=1,mode='free'),original['month'],object(),object()
        with patch.object(c.old,'inspect',return_value=original),patch.object(
                c.resource,'independent',return_value=result()) as evaluate:
            altered = deepcopy(original)
            altered['support'] = 'different signed roots'
            with self.assertRaises(ValueError):
                c.inspect(489,item,altered)
            evaluate.assert_not_called()
            actual = c.inspect(489,item,original)
            evaluate.assert_called_once_with(item[0],item[2],item[3],{'bond_price':.97})
            self.assertEqual(actual['status'],later['status'])

    def test_require_both_old_and_new_audits_before_disclosure(self):
        previous,later = [],[]
        for i,m,d in c.old.KEYS:
            item = SimpleNamespace(ix=i,mode=m),d,None,None
            row = {k:str(v) for k,v in c.old.inspect(495,*item).items()}
            previous.append(row)
            later.append(c.inspect(495,item,row))
        prior = dict(source=495,checks=[494,496,500,502],totals=c.old.summary(previous),
                     local_sha256={'antecedents.csv':'same'})
        logs = [dict(id=504,source=495,version=v,antecedent_dir=v,antecedent_sha256='audit '+v,
                     original=prior['local_sha256'],inputs=[],sha256_lf={},
                     local_sha256={'resources.csv':'identical'}) for v in 'AB']

        def check(right,stamps):
            with patch.object(c.old,'compare',return_value=prior),patch.object(c,'read',side_effect=logs), \
                    patch.object(c,'digest',side_effect=stamps),patch.object(c,'fingerprints',return_value={}), \
                    patch.object(c,'rows',side_effect=[later,right,previous]):
                return c.compare('A','B')
        stamps = ['audit A','audit B']
        report = check(later,stamps)
        self.assertEqual(report['totals']['outcomes']['missing_pair'],104)
        self.assertTrue(report['verified_source_tree_required'] and report['necessary_conditions_only'])
        self.assertTrue(report['prior_plan_and_portfolio_required'])
        self.assertFalse(report['equilibrium_established'] or report['source_tree_reverified_here'])
        with self.assertRaises(ValueError):
            check(later,['audit A','different'])
        with self.assertRaises(ValueError):
            check(later[:-1],stamps)


if __name__=='__main__':
    unittest.main()
