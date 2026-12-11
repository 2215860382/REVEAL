"""Synthetic explicit Whisper-schema conversion, not real-release validation."""
import json
from pathlib import Path
import tempfile
import unittest
from scripts.lvb_json2srt import convert,timestamp,main


class SubtitleConverterTests(unittest.TestCase):
    def test_rounding_and_sorting(self):
        self.assertEqual(timestamp(59.9996),'00:01:00,000')
        s=convert({'segments':[{'start':2.5,'end':4,'text':' second '},{'start':0,'end':1,'text':'first'}]})
        self.assertTrue(s.startswith('1\n00:00:00,000 --> 00:00:01,000\nfirst'))
        self.assertIn('2\n00:00:02,500',s)

    def test_unknown_layout_and_bad_time_rejected(self):
        for x in [[],{'chunks':[]},{'segments':[{'start':1,'end':0,'text':'bad'}]},
                  {'segments':[{'start':float('nan'),'end':2,'text':'bad'}]},
                  {'segments':[{'start':True,'end':2,'text':'bad'}]}]:
            with self.assertRaises(ValueError):convert(x)

    def test_cli_requires_format_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);src=p/'a.json';out=p/'v.srt'
            src.write_text(json.dumps({'segments':[dict(start=0,end=1,text='cue')]}))
            args=['--input',str(src),'--out',str(out),'--format','whisper-segments','--time-unit','seconds']
            self.assertEqual(main(args),0)
            with self.assertRaises(FileExistsError):main(args)

if __name__=='__main__':unittest.main()
