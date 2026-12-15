# Validation

Tested on an Apple M1 Mac in a fresh Python 3.11 environment. The three published detector downloads passed the study checksum checks. Five regression tests passed, including interruption and resume, input changes, confidence exactly at .98, the Norwegian alias, unsupported language, missing values, and chronological sampling of 12 frames.

On the 32-second moving-pattern fixture, all 175 appearance, 69 acoustic (including MFCC), and 13 motion/shot outputs matched the supplied study functions within rtol 1e-8 and atol 1e-9. Motion used frame pairs 0–60, 60–180 and 180–300 at 12 fps. This comparison used generated media. The original private study corpus was unavailable for comparison.

Notebook 00, notebook 01, and notebook 03 completed in Jupyter. The text check selected the English 3.8.0 pipeline. A known seven-word transcript over 30 seconds yielded 14 words/minute. The assessment toolkit loaded and validated the nested 99- and 133-feature exports using real audiovisual measurements and a supplied reference transcript.

Notebook 02 ran the actual Whisper large language detector on two speech fixtures. One scored below .98 and the other qualified. Full transcription of the eligible 25-second example on CPU exceeded the 20-minute validation cell limit twice. Full ASR-to-linguistic export remains to be verified on a suitable GPU before claiming end-to-end release validation. The notebook does not impose that test timeout on interactive users.

The MediaPipe 0.10.21 wheel installed and executed the hand detector on this Mac. Its internal wheel metadata reports an x86_64 tag, which pip check flagged on arm64. Only the English spaCy pipeline was exercised. Independent reader testing remains open. For that test, ask a reader to follow the README in a clean environment and locate an exported row and its cohort eligibility without assistance.

After this validation the transcription checkpoint was changed from Whisper large to Whisper turbo, as in the study. Screening still uses large. Transcription with turbo has not yet been run in this release.

## Version 1.0.1

Version 1.0.1 was validated by recomputing the study from the original corpus of 20,180 sampled videos on an NVIDIA DGX Spark (aarch64, Python 3.11, mediapipe 0.10.18, spaCy 3.8.7, since the pinned versions have no aarch64 wheels). Download, language screening and transcription were not repeated: the study transcripts were imported with `import_transcripts`. All other stages, the feature selection, the probing of the three reference representations and the donor analysis were rerun with this release.

- The selection reproduced the 133-feature MAVIC v1 vocabulary exactly. All 72 SD and volatility pairs exceed |r| = .80 (minimum .831).
- Acoustic measures matched the study to about four significant digits. Appearance and motion measures differ slightly because frames are now decoded losslessly.
- With the study's unstripped transcripts, all text measures reproduce the study values exactly. The release strips leading and trailing whitespace from transcripts (as the transcription stage always did), which shifts dependency and length measures slightly.
- Coverage scores correlate .999 in rank with the preprint scores; per-model means by modality differ by at most .005.
- 14 extraction tests and 130 assessment tests pass.

The full run exposed and fixed: a memory leak in the hand detector, a hang of the parallel executor on resume, a failure of text measures for Korean, Japanese and Chinese after another language in the same process, and NaN instead of zero for constant series in angular deviation and volatility.
