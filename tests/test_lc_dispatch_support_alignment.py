"""Synthetic signed vertices, bounded archive reads and the portable #969 receipt."""
import io
from copy import deepcopy
from unittest import TestCase
from zipfile import ZipFile

import numpy as np

from scripts.lc_evidence import dispatch_support_alignment as m


class Alignment(TestCase):
    def test_joint_competition_is_not_third_leg_only(self):
        h = m.margin(.04,np.array([-.035]))
        hj = m.margin(.04,np.array([-.035,.002]))
        np.testing.assert_allclose(h,[.075,.005])
        np.testing.assert_allclose(hj,[.075,.005,.038,.042])
        self.assertAlmostEqual(hj.min(),h.min())
        self.assertGreater(hj[2:].min()-hj[:2].min(),0.)

    def test_switch_respects_tied_vertices(self):
        self.assertEqual(m.changed(np.array([1.,1.]),np.array([2.,1.])),0)
        self.assertEqual(m.changed(np.array([1.,2.]),np.array([2.,1.])),1)

    def test_normalized_and_original_unit_gains(self):
        self.assertEqual(m.support(np.array([-1.e-9,2.]),.5),0)
        self.assertEqual(m.support(np.array([-1.e-9,2.]),20.),1)
        self.assertEqual(m.support(np.array([-2.e-8,2.]),.2),1)

    def test_read_first_row(self):
        array = np.arange(176*3,dtype=float).reshape(176,3)
        archive = io.BytesIO()
        np.savez(archive,data=array,invalid=array[:5])
        with ZipFile(archive) as z:
            np.testing.assert_array_equal(m.first_row(z,'data'),array[0])
            with self.assertRaises(ValueError):
                m.first_row(z,'invalid')

    def test_portable_receipt_requires_signed_counts(self):
        signed = m.read(m.PUBLIC)
        m.verify(signed)
        for key,value in (('count',24),('disagreements',1)):
            z = deepcopy(signed)
            z['results']['0.001']['3'][key] = value
            z['sha'] = m.seal({k:v for k,v in z.items() if k!='sha'})
            with self.assertRaises(ValueError):
                m.verify(z)
