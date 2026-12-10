import tempfile
import unittest
from pathlib import Path
from scripts.validate_data_intake import validate

class DataIntakeValidationTests(unittest.TestCase):
    def test_valid_observation_row(self):
        header = ("series_id,period_start,period_end,frequency,value,unit,provider,source_url,"
                  "source_document,publication_date,retrieved_on,grade,geography,tax_basis,"
                  "method_version,observation_type,use_layer,notes\n")
        row = ("spot,2025-01-01,2025-01-31,monthly,75000,CNY/tonne,SMM,"
               "https://example.com/data,export.csv,2025-02-01,2026-12-10,battery,,,v1,actual,A_CORE,verified\n")
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"obs.csv"; path.write_text(header+row,encoding="utf-8")
            errors,_,count=validate(path,"observations")
        self.assertEqual(count,1); self.assertEqual(errors,[])
    def test_duplicate_month_is_rejected(self):
        header = ("series_id,period_start,period_end,frequency,value,unit,provider,source_url,"
                  "source_document,publication_date,retrieved_on,grade,geography,tax_basis,"
                  "method_version,observation_type,use_layer,notes\n")
        row = ("spot,2025-01-01,2025-01-31,monthly,75000,CNY/tonne,SMM,"
               "https://example.com/data,export.csv,2025-02-01,2026-12-10,battery,,,v1,actual,A_CORE,verified\n")
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"obs.csv"; path.write_text(header+row+row,encoding="utf-8")
            errors,_,count=validate(path,"observations")
        self.assertEqual(count,2); self.assertTrue(any("duplicate key" in e for e in errors))
    def test_inventory_requires_method_version(self):
        header = ("observation_date,inventory_stage,owner_type,physical_tonnes,product_grade,"
                  "geography,ownership_basis,coverage_scope,method_version,frequency,provider,"
                  "source_url,source_document,retrieved_on,notes\n")
        row = ("2026-01-01,upstream,producer,100,battery,CN,owner,upstream,,weekly,SMM,"
               "https://example.com,notice,2026-12-10,\n")
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"inventory.csv"; path.write_text(header+row,encoding="utf-8")
            errors,_,_=validate(path,"inventory")
        self.assertTrue(any("method_version is required" in e for e in errors))

if __name__=="__main__": unittest.main()
