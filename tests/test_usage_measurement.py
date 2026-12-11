"""Opt-in usage: fake HTTP methods and small local child processes only."""
from __future__ import annotations
import ast
import concurrent.futures
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock
import warnings
from src.utils.usage import record_api_usage, summarize_usage
from tools.measure_run import run_measured, main
ROOT=Path(__file__).resolve().parents[1]


def api_method(file,name):
    tree=ast.parse((ROOT/file).read_text())
    method=next(x for x in ast.walk(tree) if isinstance(x,ast.FunctionDef) and x.name==name)
    method.decorator_list=[]
    module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),method],type_ignores=[])
    ns={'_log':SimpleNamespace(warning=lambda *a:None)}
    exec(compile(ast.fix_missing_locations(module),str(file),'exec'),ns)
    return ns[name]


class UsageMeasurementTests(unittest.TestCase):
    def test_off_by_default_no_io(self):
        with mock.patch.dict(os.environ,{},clear=True),mock.patch('src.utils.usage.os.open',side_effect=AssertionError('no IO')):
            self.assertFalse(record_api_usage({'usage':{'total_tokens':3}},'test'))

    def test_missing_usage_is_null_not_zero_and_no_sensitive_response_data(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'usage.jsonl'
            with mock.patch.dict(os.environ,{'REVEAL_USAGE_LOG':str(p)}):
                self.assertTrue(record_api_usage({'choices':[{'message':{'content':'private answer'}}]},'test'))
            row=json.loads(p.read_text());self.assertIsNone(row['total_tokens'])
            self.assertNotIn('private answer',p.read_text());self.assertEqual(p.stat().st_mode&0o777,0o600)
            report=summarize_usage(p);self.assertIsNone(report['usage']['total_tokens']['reported_sum'])
            self.assertEqual(report['usage']['total_tokens']['responses_missing'],1)

    def test_threads_append_whole_events(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'u.jsonl'
            with mock.patch.dict(os.environ,{'REVEAL_USAGE_LOG':str(p)}):
                with concurrent.futures.ThreadPoolExecutor(8) as ex:
                    self.assertTrue(all(ex.map(lambda i:record_api_usage({'usage':{'total_tokens':i}},'thread'),range(40))))
            report=summarize_usage(p);self.assertEqual(report['observed_successful_json_responses'],40)
            self.assertEqual(report['usage']['total_tokens']['reported_sum'],sum(range(40)))

    def test_unsafe_target_warns_not_changes_answer_flow(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'u';p.write_text('');p.chmod(0o644)
            with mock.patch.dict(os.environ,{'REVEAL_USAGE_LOG':str(p)}),self.assertWarns(RuntimeWarning):
                self.assertFalse(record_api_usage({'usage':{}},'test'))

    def test_actual_client_api_return_and_retry_scope(self):
        llm=api_method('src/clients/llm_client.py','_chat_api')
        vlm=api_method('src/clients/vlm_client.py','_generate')
        class Response:
            def __init__(self,code):self.status_code=code
            def raise_for_status(self):
                if self.status_code>=400:raise RuntimeError('failed')
            def json(self):return {'choices':[{'message':{'content':'A'}}],'usage':{'prompt_tokens':3,'completion_tokens':1,'total_tokens':4}}
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'u.jsonl';responses=iter([Response(502),Response(200),Response(200)])
            req=SimpleNamespace(post=lambda *a,**kw:next(responses),exceptions=SimpleNamespace(HTTPError=RuntimeError))
            client=SimpleNamespace(_api_endpoints=['http://localhost:1','http://localhost:2'],_api_lock=threading.Lock(),
                                   _api_rr=0,_api_model='fake',_requests=req,default_max_new_tokens=10)
            with mock.patch.dict(os.environ,{'REVEAL_USAGE_LOG':str(p)}):
                self.assertEqual(llm(client,[{'role':'user','content':'question'}],10,0.0,False),'A')
                self.assertEqual(vlm(client,[{'role':'user','content':'question'}]),'A')
            report=summarize_usage(p)
            self.assertEqual(report['observed_successful_json_responses'],2)  # 3 attempts != 2 successes
            self.assertEqual(report['usage']['total_tokens']['reported_sum'],8)
            self.assertFalse(report['covers_all_attempts_or_billing'])

    def test_duplicate_and_malformed_telemetry_flagged(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'u'
            row=dict(event_id='a',kind='successful_http_json_response_not_all_attempts',prompt_tokens=None,completion_tokens=None,total_tokens=5)
            p.write_text(json.dumps(row)+'\n'+json.dumps(row)+'\nnot json\n')
            report=summarize_usage(p);self.assertEqual(report['malformed_or_duplicate_events'],2)
            self.assertEqual(report['usage']['total_tokens']['reported_sum'],5)

    def test_measure_command_declared_allocation_and_failure(self):
        report=run_measured([sys.executable,'-c','import sys;sys.exit(3)'],2)
        self.assertEqual(report['returncode'],3);self.assertGreaterEqual(report['wall_seconds'],0)
        self.assertAlmostEqual(report['declared_allocation_gpu_hours'],2*report['wall_seconds']/3600)
        self.assertFalse(report['gpu_allocation_automatically_verified']);self.assertIsNone(report['api_usage'])
        self.assertNotIn('command',report)
        self.assertIsNone(run_measured([sys.executable,'-c','pass'])['declared_allocation_gpu_hours'])

    def test_plan_does_not_execute_or_write(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'out.json';stream=io.StringIO()
            with contextlib.redirect_stdout(stream):
                self.assertEqual(main(['--out',str(p),'--',sys.executable,'-c','raise RuntimeError()']),0)
            self.assertFalse(p.exists());self.assertFalse(json.loads(stream.getvalue())['execute'])

if __name__=='__main__':unittest.main()
