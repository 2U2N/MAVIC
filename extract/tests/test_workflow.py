import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from mavic_extract import Project
from mavic_extract.export import export
from mavic_extract.speech import eligible
from mavic_extract.linguistic import pipeline_language

class WorkflowTests(unittest.TestCase):
    def test_gate_and_alias(self):
        self.assertFalse(eligible(.98))
        self.assertTrue(eligible(.98001))
        self.assertEqual(pipeline_language("no"), "nb")

    def test_restart_and_partial_exports(self):
        with TemporaryDirectory() as tmp:
            media = Path(tmp)/"videos"
            media.mkdir()
            (media/"short.mp4").write_bytes(b"fixture")
            with patch("mavic_extract.project.probe", return_value=(4, True)):
                p = Project.inspect(media,Path(tmp)/"results")
            with patch.object(Project,"_compute",return_value=({"avg_shots_per_min":0},{"observations":0})) as run:
                p.run("motion")
                resumed = Project(p.folder)
                self.assertEqual(resumed.run("motion").status[0],"cached")
                self.assertEqual(run.call_count,1)
            export(resumed)
            folder = p.folder/"exports"
            candidates = pd.read_csv(folder/"candidates.csv")
            self.assertEqual(candidates.shape,(1,272))
            self.assertEqual(candidates.avg_shots_per_min[0],0)
            self.assertEqual(pd.read_csv(folder/"full_features.csv").shape,(0,100))
            self.assertEqual(pd.read_csv(folder/"linguistic_features.csv").shape,(0,134))

    def test_chronological_keyframes_and_flow_pairs(self):
        import subprocess
        from mavic_extract import appearance, motion
        with TemporaryDirectory() as tmp:
            clip = Path(tmp)/"clock.mp4"
            subprocess.run(["ffmpeg","-loglevel","error","-f","lavfi","-i","testsrc2=size=64x64:rate=2","-t","120","-pix_fmt","yuv420p",str(clip)],check=True)
            def inspect_order(folder):
                indices = [int(p.stem.split("_")[-1]) for p in sorted(Path(folder).glob("*.png"))]
                self.assertEqual(indices,list(range(12)))
                return {},{}
            with patch.object(appearance,"summarize",inspect_order):
                _,detail = appearance.measure(clip,120,Path(tmp)/"preview.png")
            self.assertEqual(detail["timestamps"],list(range(5,120,10)))
            _,detail = motion.process_video(clip)
            self.assertEqual(detail["frame_pairs"][:3],[[0,10],[10,30],[30,50]])

    def test_resume_after_interruption(self):
        with TemporaryDirectory() as tmp:
            videos = Path(tmp)/"videos"
            videos.mkdir()
            for name in ("a.mp4","b.mp4"):
                (videos/name).write_bytes(name.encode())
            with patch("mavic_extract.project.probe", return_value=(20,True)):
                p = Project.inspect(videos,Path(tmp)/"results")
            result = ({"mean_freq_centroid": 440},{"observations":2})
            with patch.object(Project,"_compute",side_effect=[result,KeyboardInterrupt()]):
                with self.assertRaises(KeyboardInterrupt):
                    p.run("acoustic")
            with patch.object(Project,"_compute",return_value=result) as call:
                statuses = Project(p.folder).run("acoustic").status.tolist()
                self.assertEqual(statuses,["cached","completed"])
                self.assertEqual(call.call_count,1)
            (videos/"a.mp4").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"changed"):
                p.run("acoustic")

    def test_unsupported_language(self):
        from mavic_extract.linguistic import measure
        values,detail = measure({"detail":{"language":"ar","text":"مرحبا"}},5,["en_core_web_md"])
        self.assertEqual(values,{})
        self.assertIn("No selected pipeline",detail["reason"])


class RecomputeFixTests(unittest.TestCase):
    """Behaviour fixed or added in 1.0.1."""

    def test_identical_flow_angles_have_zero_deviation(self):
        import numpy as np
        from mavic_extract.motion import circular_mean_std
        _, deviation = circular_mean_std(np.full(17, 3.415138))
        self.assertEqual(deviation, 0.0)

    def test_constant_acoustic_series_has_zero_volatility(self):
        import math
        from mavic_extract.acoustic import calculate_volatility
        self.assertEqual(calculate_volatility([0.0, 0.0, 0.0]), 0.0)
        self.assertTrue(math.isnan(calculate_volatility([0.3])))

    def test_metadata_duration_source(self):
        import json
        with TemporaryDirectory() as tmp:
            media = Path(tmp)/"videos"
            media.mkdir()
            for name in ("a", "live"):
                (media/f"{name}.mp4").write_bytes(name.encode())
            (media/"a.info.json").write_text(json.dumps({"id": "a", "duration": 31}))
            (media/"live.info.json").write_text(json.dumps({"id": "live", "duration": None}))
            with patch("mavic_extract.project.probe", return_value=(30.4, True)):
                p = Project.inspect(media, Path(tmp)/"results", duration_source="metadata")
            export(p)
            candidates = pd.read_csv(p.folder/"exports/candidates.csv").set_index("video_id")
            self.assertEqual(candidates.loc["a","duration_seconds"], 31)
            self.assertTrue(pd.isna(candidates.loc["live","duration_seconds"]))
            missing = pd.read_csv(p.folder/"exports/missing.csv")
            reason = missing.query("video_id == 'live' and feature == 'duration_seconds'").reason.item()
            self.assertIn(".info.json", reason)
            def described(project):
                dictionary = pd.read_csv(project.folder/"exports/feature_dictionary.csv").set_index("feature")
                return dictionary.loc["duration_seconds", "definition"]
            self.assertIn("YouTube", described(p))
            with patch("mavic_extract.project.probe", return_value=(30.4, True)):
                q = Project.inspect(media, Path(tmp)/"file-results")
            self.assertEqual(Project.feature_duration(q.manifest[0]), 30.4)
            export(q)
            self.assertIn("video file", described(q))
            with self.assertRaises(ValueError):
                Project.inspect(media, Path(tmp)/"x", duration_source="youtube")

    def test_imported_transcripts_feed_text_stage_and_survive_reruns(self):
        from mavic_extract.transcripts import import_transcripts
        with TemporaryDirectory() as tmp:
            media = Path(tmp)/"videos"
            media.mkdir()
            for name in ("talk", "music", "quiet"):
                (media/f"{name}.mp4").write_bytes(name.encode())
            with patch("mavic_extract.project.probe", return_value=(60, True)):
                p = Project.inspect(media, Path(tmp)/"results")
            table = pd.DataFrame({"video_id": ["talk", "quiet"], "language": ["en", "en"],
                                  "lang_confidence": [0.995, 0.97], "text": [" Hello there. ", "hm"]})
            summary = import_transcripts(p, table, source="test").set_index("video_id")
            self.assertTrue(summary.loc["talk","transcript"])
            self.assertFalse(summary.loc["quiet","eligible"])
            self.assertFalse(summary.loc["music","eligible"])
            talk = p.manifest[[r["video_id"] for r in p.manifest].index("talk")]
            self.assertEqual(p.record(talk, "transcription")["detail"]["text"], "Hello there.")
            self.assertEqual(p.record(talk, "language")["values"]["lang_confidence"], 0.995)
            with patch("mavic_extract.speech.screen", side_effect=AssertionError("Whisper ran")):
                statuses = p.run("language", device="cuda").status.tolist()
            self.assertEqual(statuses, ["cached"]*3)
            seen = {}
            def fake_measure(transcription, duration, models):
                if not transcription["detail"].get("text"):
                    return {}, {"reason": transcription["detail"]["reason"]}
                seen[transcription["detail"]["text"]] = duration
                return {"alpha_ratio": 1.0}, {}
            with patch("mavic_extract.linguistic.measure", side_effect=fake_measure):
                text = p.run("text", models=["en_core_web_md"]).set_index("video_id")
            self.assertEqual(seen, {"Hello there.": 60})
            self.assertEqual(text.loc["talk","status"], "completed")
            self.assertEqual(text.loc["music","status"], "skipped")
            with self.assertRaisesRegex(ValueError, "not in the project"):
                import_transcripts(p, pd.DataFrame({"video_id": ["other"], "language": ["en"], "lang_confidence": [1.0], "text": ["x"]}))

    def test_words_per_minute_is_doc_length_per_minute(self):
        import spacy
        from mavic_extract import linguistic
        nlp = spacy.blank("en")
        for group in ("quality", "descriptive_stats"):
            nlp.add_pipe(f"textdescriptives/{group}")
        with patch.object(linguistic, "pipeline", return_value=nlp):
            values, detail = linguistic.measure({"detail": {"language": "en", "text": "Hello there, you."}}, 30, ["en_core_web_md"])
        self.assertEqual(detail["doc_length"], 5)
        self.assertEqual(values["doc_length"], 5)
        self.assertEqual(values["words_per_minute"], 10)

    def test_text_measures_do_not_depend_on_language_order(self):
        # Regression: TextDescriptives binds its extensions to the first pipeline in a process,
        # so Korean after English failed in the syllable counter.
        import subprocess, sys
        from importlib import metadata
        for name in ("en_core_web_md", "ko_core_news_md"):
            try:
                metadata.version(name)
            except metadata.PackageNotFoundError:
                self.skipTest(f"{name} is not installed")
        script = """
import json, sys
from mavic_extract.linguistic import measure
texts = {"en": "The weather is nice today. We walk to the park together.", "ko": "오늘 날씨가 좋습니다. 우리는 함께 공원에 갑니다."}
models = ["en_core_web_md", "ko_core_news_md"]
out = [measure({"detail": {"language": lang, "text": texts[lang]}}, 60, models)[0] for lang in sys.argv[1:]]
print(json.dumps([{k: (None if v != v else v) for k, v in item.items()} for item in out]))
"""
        def run(*langs):
            done = subprocess.run([sys.executable, "-c", script, *langs], capture_output=True, text=True, check=True)
            return json.loads(done.stdout.strip().splitlines()[-1])
        import json
        en, ko = run("en")[0], run("ko")[0]
        self.assertEqual(run("en", "ko", "en"), [en, ko, en])
        self.assertEqual(run("ko", "en", "ko"), [ko, en, ko])
        self.assertIsNotNone(en["flesch_reading_ease"])
        self.assertIsNone(ko["flesch_reading_ease"])

    def test_parallel_workers_match_sequential(self):
        import subprocess
        with TemporaryDirectory() as tmp:
            media = Path(tmp)/"videos"
            media.mkdir()
            for i, source in enumerate(("testsrc2", "mandelbrot")):
                subprocess.run(["ffmpeg","-loglevel","error","-f","lavfi","-i",f"{source}=size=64x64:rate=4","-t","25","-pix_fmt","yuv420p",str(media/f"v{i}.mp4")],check=True)
            one = Project.inspect(media, Path(tmp)/"one")
            two = Project.inspect(media, Path(tmp)/"two")
            self.assertEqual(one.run("motion").status.tolist(), ["completed"]*2)
            self.assertEqual(two.run("motion", workers=2).status.tolist(), ["completed"]*2)
            for row in one.manifest:
                self.assertEqual(one.record(row, "motion")["values"], two.record(row, "motion")["values"])

    def test_parallel_resume_with_cached_videos_and_several_batches(self):
        # Regression: cached videos first, then more pending videos than one worker may process.
        # With max_tasks_per_child the executor retired its workers on cached jobs and hung.
        import subprocess
        from unittest import mock
        from mavic_extract import project as project_module
        with TemporaryDirectory() as tmp:
            media = Path(tmp)/"videos"
            media.mkdir()
            for i in range(7):
                subprocess.run(["ffmpeg","-loglevel","error","-f","lavfi","-i",f"testsrc2=size=32x32:rate=2","-t",str(12+i),"-pix_fmt","yuv420p",str(media/f"v{i}.mp4")],check=True)
            project = Project.inspect(media, Path(tmp)/"out")
            for row in project.manifest[:3]:
                project._process(row, "motion", {}, "cpu", ())
            with mock.patch.object(project_module, "WORKER_TASKS", 1):
                summary = project.run("motion", workers=2)
            self.assertEqual(summary.video_id.tolist(), [row["video_id"] for row in project.manifest])
            self.assertEqual(summary.status.tolist(), ["cached"]*3 + ["completed"]*4)

    def test_registry_keeps_study_candidate_order_and_names(self):
        from importlib.resources import files
        registry = pd.read_csv(files("mavic_extract").joinpath("data/registry.csv"))
        self.assertTrue(registry.display_name.notna().all())
        order = registry.query("candidate == 1").feature.tolist()
        # Greedy correlation rejection keeps the earlier of two redundant features, so the
        # study order decides these MAVIC v1 choices.
        self.assertLess(order.index("hue_contrast_mean"), order.index("hue_low_dof_mean"))
        self.assertLess(order.index("saturation_contrast_sd"), order.index("saturation_low_dof_sd"))
        self.assertLess(order.index("automated_readability_index"), order.index("sentence_length_mean"))
        self.assertEqual(order[-1], "words_per_minute")
