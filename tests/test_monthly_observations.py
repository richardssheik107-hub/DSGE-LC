"""Guard transformations that could otherwise fabricate evidence for shocks."""
import importlib.util
import tempfile
import unittest
from datetime import date
from pathlib import Path

SPEC = importlib.util.spec_from_file_location('obs', Path(__file__).resolve().parents[1] / 'scripts/build_monthly_observations.py')
obs = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(obs)


def nbs_row(month, measure, rate, release, basket='2020'):
    return dict(month=month, series='CPI', measure=measure, rate_pct=str(rate),
                comparison_index=str(100 + rate), release_date=release, basket_base_year=basket)


class MonthlyObservationsTest(unittest.TestCase):
    def test_chain_uses_mom_not_yoy_and_anchors_correctly(self):
        rows = [nbs_row('2020-01','mom',2,'2020-02-10','2015'),
                nbs_row('2020-01','yoy',50,'2020-02-10','2015'),
                nbs_row('2020-02','mom',1,'2020-03-10'),
                nbs_row('2020-02','yoy',40,'2020-03-10')]
        p, missing = obs.nbs_panel(rows, date(2020,4,1), series=('CPI',))
        self.assertFalse(missing)
        self.assertEqual(p[0]['cpi_chain_2020_01'], 1)
        self.assertAlmostEqual(p[1]['cpi_chain_2020_01'], 1.01)
        self.assertEqual(p[1]['basket_changed'], 1)

    def test_missing_month_does_not_get_filled_or_restart_chain(self):
        rows = [nbs_row(m,k,1,r) for m,r in [('2020-01','2020-02-10'),('2020-03','2020-04-10')]
                for k in ('mom','yoy')]
        p, missing = obs.nbs_panel(rows,date(2020,5,1),series=('CPI',))
        self.assertEqual(len(p),3)
        self.assertEqual(len(missing),2)
        self.assertIsNone(p[1]['cpi_chain_2020_01'])
        self.assertIsNone(p[2]['cpi_chain_2020_01'])

    def test_asof_drops_future_releases_and_rejects_duplicates(self):
        rows = [nbs_row(m,k,1,r) for m,r in [('2020-01','2020-02-10'),('2020-02','2020-03-10')]
                for k in ('mom','yoy')]
        p, _ = obs.nbs_panel(rows,date(2020,3,1),series=('CPI',))
        self.assertEqual(len(p),1)
        with self.assertRaises(ValueError):
            obs.nbs_panel(rows + [rows[0]],date(2020,4,1),series=('CPI',))

    def test_partial_month_and_missing_fx_are_never_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'fx.csv'
            path.write_text('month,tenor,n_source_dates,n_numeric,last_source_date,last_observation,mean,month_in_progress\n2020-01,,20,20,2020-01-31,7,7,False\n2020-02,,4,4,2020-02-06,7.1,7.1,True\n')
            p, meta = obs.optional_monthly(path,'fx',date(2020,2,10))
            self.assertEqual(list(p),['2020-01'])
            self.assertEqual(meta['excluded_partial_month_keys'],[['2020-02']])
        self.assertEqual(obs.optional_monthly(None,'fx',date(2020,2,10))[0],{})

    def test_monthly_conversion_needs_verified_fx_and_keeps_ore_unit(self):
        core = [dict(month='2020-01',lc_spot_cny_t='100',sc6_cif_usd_t='20',
                     lc_output_total_t='5',battery_install_gwh='2',usd_cny_fred_exchus_monthly_avg='99')]
        nbs = [dict(month='2020-01',cpi_chain_2020_01=2.,ppi_chain_2020_01=4.)]
        p = obs.assemble(core,nbs)[0]
        self.assertIsNone(p['sc6_cif_cny_t_monthly_product_approx'])
        self.assertEqual(p['lc_spot_cpi_deflated_cny202001_t'],50.)
        p = obs.assemble(core,nbs,{'2020-01':{'cfets_cny_usd_mean':7.}})[0]
        self.assertEqual(p['sc6_cif_cny_t_monthly_product_approx'],140.)
        self.assertEqual(p['sc6_cif_cpi_deflated_cny202001_t_approx'],70.)

    def test_context_gaps_do_not_drop_core_months_or_replace_with_zero(self):
        core = [dict(month=m,lc_spot_cny_t='100',sc6_cif_usd_t='20',
                     lc_output_total_t='5',battery_install_gwh='2') for m in ('2020-01','2020-02')]
        nbs = [dict(month=m,cpi_chain_2020_01=1.,ppi_chain_2020_01=1.) for m in ('2020-01','2020-02')]
        p = obs.assemble(core,nbs,context={'2020-02':{'smm_lc_imports_t':'3'}})
        self.assertEqual(len(p),2)
        self.assertNotIn('smm_lc_imports_t',p[0])
        self.assertEqual(p[1]['smm_lc_imports_t'],'3')
        serialized = list(obs.csv.DictReader(obs.io.StringIO(obs.csv_bytes(p).decode())))
        self.assertEqual(serialized[0]['smm_lc_imports_t'],'')

    def test_cost_boundary_months_remain_outside_main_sample(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)/'costs.csv'
            p.write_text('month,route,main_sample,nominal_cost_mean_cny_t,nominal_cost_last_cny_t,cpi_deflated_cost_mean_cny202001_t,n_cost_quotes\n2022-10,lepidolite,False,10,10,9,2\n2022-11,lepidolite,True,11,11,10,20\n')
            rows, meta = obs.load_costs(p)
            self.assertEqual(list(rows),['2022-11'])
            self.assertEqual(meta['excluded_boundary_route_months'],[['2022-10','lepidolite']])


if __name__ == '__main__':
    unittest.main()
