"""Synthetic normalized-development, disjoint split and exact-pool workflow tests."""
from __future__ import annotations
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import yaml
from src.dataloader.development import load_development, validate_record
from tools.development_workflow import normalize, split_by_video, consolidate_exact, frontier, main


def question(i=0,video='v0'):
    return dict(sample_idx=i,video_id=video,question_id=f'q{i}',question_type='count',
                question='How many?',candidates=['one','two'],answer_index=1,video_path=video+'.mp4')


def criterion(name='count'):
    return dict(name=name,description='Enumerate visible instances',score_1='all',
                score_half='some',score_0='none',weight=2.0,failure_repair_action='refine_query')


class DevelopmentWorkflowTests(unittest.TestCase):
    def test_explicit_map_and_answer_format(self):
        row=question();row['answer_index']='B'
        mapping={k:k for k in row}
        result=normalize([row],mapping,'letter')
        self.assertEqual(result[0]['answer_index'],1)
        with self.assertRaises(ValueError):normalize([row],mapping,'index')
        with self.assertRaises(ValueError):normalize([row],{},'letter')

    def test_loader_adapter_and_real_input_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td);(d/'v0.mp4').touch();p=d/'q.jsonl';p.write_text(json.dumps(question())+'\n')
            b=dict(name='normalized_development',role='development',source_dataset='VideoMarathon',
                   questions_path=str(p),video_dir=str(d))
            sample=load_development(b)[0]
            self.assertEqual(sample.answer,'two')
            from experiments.reveal_27b import load_samples
            self.assertEqual(load_samples({'benchmark':b})[0],sample)
            from tools.inspect_dataset import inspect
            report=inspect({'benchmark':b})
            self.assertEqual(report['loaded_questions'],1)
            self.assertEqual(report['missing_loaded_video_ids'],[])
            b['role']='evaluation'
            with self.assertRaises(ValueError):load_development(b)

    def test_duplicates_bad_answers_and_unsafe_video_ids(self):
        mapping={k:k for k in question()}
        with self.assertRaises(ValueError):normalize([question(),question()],mapping)
        for update in [dict(answer_index=True),dict(answer_index=10),dict(video_id='../escape'),dict(candidates=['one','one'])]:
            with self.assertRaises(ValueError):validate_record(dict(question(),**update))
        a=question();b=question(1);b['video_path']='different.mp4'
        with self.assertRaises(ValueError):normalize([a,b],mapping)

    def test_video_disjoint_seeded_split_no_evaluation_overlap(self):
        data=[question(0,'v0'),question(1,'v0'),question(2,'v1'),question(3,'v2')]
        train,held=split_by_video(data,.25,17)
        self.assertFalse({r['video_id'] for r in train}&{r['video_id'] for r in held})
        self.assertEqual((train,held),split_by_video(data,.25,17))
        self.assertEqual(len(train)+len(held),4)
        with self.assertRaises(ValueError):split_by_video(data,.25,17,['v0'])
        with self.assertRaises(ValueError):split_by_video(data,1.0,17)
        with self.assertRaises(ValueError):split_by_video([question()],.2,17)

    def test_consolidation_exact_only_and_normalized_weights(self):
        c=criterion();other=criterion('different_name_same_description')
        result=consolidate_exact({'general':{'rubric_criteria':[c]},'templates':{'count':{'rubric_criteria':[c,other]}}})
        pool=result['general']['rubric_criteria']
        self.assertEqual(len(pool),2)  # no inferred semantic merging
        self.assertAlmostEqual(sum(c['weight'] for c in pool),1)
        self.assertEqual(result['general']['sufficient_threshold'],.7)
        conflict=dict(c,description='different definition')
        with self.assertRaises(ValueError):consolidate_exact({'general':{'rubric_criteria':[c,conflict]}})
        with self.assertRaises(ValueError):consolidate_exact({'general':{'rubric_criteria':[dict(c,weight=float('nan'))]}})

    def test_frontier_requires_complete_fixed_tau_scores(self):
        pairs=[{'pair_id':'good'},{'pair_id':'bad'}]
        scores=[dict(pair_id='good',strong_score=.7,weak_score=.69),dict(pair_id='bad',strong_score=.9,weak_score=.7)]
        self.assertEqual(frontier(pairs,scores,.7),[pairs[1]])
        with self.assertRaises(ValueError):frontier(pairs,scores[:1],.7)
        with self.assertRaises(ValueError):frontier(pairs,[dict(scores[0],weak_score=float('nan')),scores[1]],.7)

    def test_normalize_cli_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td);src=d/'source.json';mp=d/'map.yaml';out=d/'normalized.jsonl'
            row=question();src.write_text(json.dumps([row]));mp.write_text(yaml.safe_dump({k:k for k in row}))
            args=['normalize','--input',str(src),'--input-format','json','--field-map',str(mp),'--answer-format','index','--out',str(out)]
            with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(main(args),0)
            self.assertEqual(json.loads(out.read_text())['answer_index'],1)
            with self.assertRaises(FileExistsError):main(args)

    def test_search_is_inert_unless_execute_and_development_only(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td);q=d/'q.jsonl';q.write_text(json.dumps(question())+'\n');bank=d/'bank';bank.mkdir()
            config=d/'dev.yaml';config.write_text(yaml.safe_dump({'benchmark':{'name':'normalized_development','role':'development',
                'source_dataset':'VideoMarathon','questions_path':str(q),'video_dir':str(d)}}))
            rub=d/'pool.yaml';rub.write_text(yaml.safe_dump({'general':{'rubric_criteria':[criterion()]}}))
            args=['search','--config',str(config),'--memory-dir',str(bank),'--rubric',str(rub),'--out-dir',str(d/'runs'),
                  '--k','1','3','--tau','.6','.7','--theta','.8','--api-url','http://localhost:8000',
                  '--api-model','fake','--embed-api-url','http://localhost:9000']
            output=io.StringIO()
            with contextlib.redirect_stdout(output):self.assertEqual(main(args),0)
            plan=json.loads(output.getvalue());self.assertFalse(plan['execute']);self.assertEqual(len(plan['runs']),4)
            self.assertFalse((d/'runs').exists())
            self.assertTrue(all(r['env']['REVEAL_SUFFICIENCY_AGG']=='min' for r in plan['runs']))

    def test_cli_help_without_model(self):
        p=subprocess.run([sys.executable,'tools/development_workflow.py','--help'],capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr);self.assertIn('consolidate',p.stdout)

if __name__=='__main__':unittest.main()
