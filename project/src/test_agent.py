"""Small deterministic regression tests; no external dataset required."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from agent import audit, make_report, run_agent
from checks import Finding, detect, read_csv, schema_of, schema_summary


def log_frame() -> pd.DataFrame:
    return pd.DataFrame({'epoch':['1','2','3','4'], 'train_loss':['1','0.8','0.6','0.4'],
                         'val_acc':['0.55','0.6','0.75','0.8'], 'val_macro_f1':['0.4','0.5','0.6','0.7'],
                         'lr':['0.001']*4,'seconds':['2','4','6','8']},dtype='string')


class AgentTests(unittest.TestCase):
    def test_log_schema_and_types(self):
        df=log_frame(); df.at[1,'val_acc']='75'; df.at[2,'train_loss']='oops'; df.at[3,'lr']=pd.NA
        self.assertEqual(schema_of(df),'log')
        self.assertEqual({f.key for f in detect(df,'log')}, {(2,'val_acc','unit'),(3,'train_loss','anomaly'),(4,'lr','missing')})

    def test_clean_log(self):
        self.assertEqual(detect(log_frame(),'log'),[])

    def test_audit_detects_missing_column_omission(self):
        df=log_frame().drop(columns=['lr']); summary=schema_summary(df,'log')
        complete=detect(df,'log')
        self.assertIn((0,'lr','missing_column'),{f.key for f in complete})
        deliberately_incomplete=[]
        report=make_report('test.csv',summary,deliberately_incomplete,limit=None)
        self.assertTrue(audit(df,summary,deliberately_incomplete,report), 'Missing required-column evidence must be independently audited')

    def test_audit_rejects_wrong_observation(self):
        df=log_frame(); summary=schema_summary(df,'log')
        issue=Finding(1,'val_acc','anomaly','9.9','wrong observation')
        self.assertTrue(audit(df,summary,[issue],make_report('test.csv',summary,[issue],None)))

    def test_feedback_preserves_source(self):
        with TemporaryDirectory() as dirname:
            root=Path(dirname); p=root/'test.csv'; df=log_frame(); df['lr']=pd.NA
            df.to_csv(p,index=False); before=p.read_bytes()
            result=run_agent(p,out=root/'out',charts=False)
            self.assertTrue(result['audit_passed']); self.assertEqual(result['attempts'],2)
            self.assertEqual(p.read_bytes(),before)
            self.assertEqual(len(result['findings']),4)
            self.assertIn('`4:lr:missing`', result['report'])
            self.assertTrue((root/'out'/'report.html').is_file())

    def test_csv_missing_and_non_numeric(self):
        with TemporaryDirectory() as dirname:
            p=Path(dirname)/'t.csv'; p.write_text('epoch,train_loss,val_acc,val_macro_f1,lr,seconds\n1,?,0.8,0.6,bad,1\n',encoding='utf-8')
            df=read_csv(p)
            self.assertEqual({f.key for f in detect(df,'log')},{(1,'train_loss','missing'),(1,'lr','anomaly')})


if __name__=='__main__':
    unittest.main(verbosity=2)
