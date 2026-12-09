import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import detect


class LoggedHttpModel(detect.HttpModel):
    def __init__(self, model, base_url):
        super().__init__(model, base_url, timeout=2400)

    def ask(self, system, prompt, images):
        answer = super().ask(system, prompt, images)
        print(answer, flush=True)
        return answer


detect.HttpModel = LoggedHttpModel
raise SystemExit(detect.main())
