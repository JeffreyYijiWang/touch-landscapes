"""Self-contained overlap inspector with transformed cell images and feature correspondences."""
import json
import shutil
from pathlib import Path


def write_viewer(out,data):
    template=Path(__file__).with_name('overlap_viewer.html').read_text(encoding='utf8')
    (out/'index.html').write_text(template.replace('/*DATA*/',json.dumps(data).replace('<',r'\u003c')),encoding='utf8')
    docs=Path(__file__).resolve().parents[1]/'docs'
    for original,destination in [('overlap-research.html','research-notes.html'),
                                 ('overlap-pipeline.svg','pipeline.svg')]:
        if (docs/original).exists():
            shutil.copyfile(docs/original,out/destination)
