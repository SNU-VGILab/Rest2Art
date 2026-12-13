# Evaluation

Joint estimation on ACD (Ang. °, Pos. dm, Type %), using the videos released with the dataset.

```bash
hf download da-eun07/rest2art --repo-type dataset --local-dir data/rest2art
bash eval/run_acd.sh
python eval/eval_joints.py --data data/rest2art --outputs outputs
```

The last command prints our numbers next to the paper's on the same objects
(`reference/paper_joints.json`). They can differ slightly: the part graph comes from GPT, and the
original evaluation script is not available, so parts are matched by bounding-box centre.
