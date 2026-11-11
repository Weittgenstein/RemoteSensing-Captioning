"""
Make pycocoevalcap's Java-based steps robust to stray stdout lines from the JVM.

On some machines (e.g. Google Colab) the JVM prints warnings such as
    [0.001s][warning][os,container] Cgroup memory controller path ... seems to have moved
to STDOUT when it starts. pycocoevalcap reads Java's stdout line by line, so:

* PTBTokenizer (used for every metric) silently pairs each tokenised caption with
  the wrong image: every prediction is shifted by the number of warning lines.
  Scores are wrong but no error is raised.
* METEOR desynchronises and fails with
      ValueError: could not convert string to float: b'14.0 15.0 8.0 ...'
  or hangs at exit.

Importing this module patches both. JVM log lines are removed and the number of
tokenised lines is checked, so a mismatch raises an error instead of silently
producing wrong scores. Where the JVM prints nothing extra, results are identical to
the unpatched implementation.

Usage (before computing metrics):
    import src.finetuning.meteor_fix  # noqa: F401
"""

import os
import re
import subprocess
import tempfile

from pycocoevalcap.meteor import meteor as _meteor
from pycocoevalcap.tokenizer import ptbtokenizer as _ptb

# JVM unified-logging lines, e.g. "[0.001s][warning][os,container] ..."
_JVM_LOG = re.compile(r"^\[\d+(\.\d+)?s\]\[(warning|info|error|debug|trace)\]")


# --------------------------------------------------------------------------
# PTBTokenizer
# --------------------------------------------------------------------------
def _robust_tokenize(self, captions_for_image):
    cmd = ["java", "-cp", _ptb.STANFORD_CORENLP_3_4_1_JAR,
           "edu.stanford.nlp.process.PTBTokenizer", "-preserveLines", "-lowerCase"]

    image_id = [k for k, v in captions_for_image.items() for _ in range(len(v))]
    sentences = "\n".join(c["caption"].replace("\n", " ")
                          for k, v in captions_for_image.items() for c in v)

    jar_dir = os.path.dirname(os.path.abspath(_ptb.__file__))
    tmp_file = tempfile.NamedTemporaryFile(delete=False, dir=jar_dir)
    tmp_file.write(sentences.encode())
    tmp_file.close()

    cmd.append(os.path.basename(tmp_file.name))
    p = subprocess.Popen(cmd, cwd=jar_dir, stdout=subprocess.PIPE)
    token_lines = p.communicate(input=sentences.rstrip())[0].decode()
    os.remove(tmp_file.name)

    lines = token_lines.split("\n")
    skipped = [line for line in lines if _JVM_LOG.match(line)]
    lines = [line for line in lines if not _JVM_LOG.match(line)]
    if skipped:
        print(f"[meteor_fix] PTBTokenizer: removed {len(skipped)} JVM log line(s)")

    # The tokenizer emits one line per sentence (plus a trailing empty line).
    if len(lines) < len(image_id) or any(line.strip() for line in lines[len(image_id):]):
        raise RuntimeError(
            f"PTBTokenizer returned {len(lines)} lines for {len(image_id)} captions; "
            "output is misaligned, refusing to compute metrics."
        )

    result = {}
    for k, line in zip(image_id, lines):
        tokens = [w for w in line.rstrip().split(" ") if w not in _ptb.PUNCTUATIONS]
        result.setdefault(k, []).append(" ".join(tokens))
    return result


_ptb.PTBTokenizer.tokenize = _robust_tokenize


# --------------------------------------------------------------------------
# METEOR
# --------------------------------------------------------------------------
def _is_stats_line(line):
    parts = line.split()
    if not parts:
        return False
    try:
        [float(p) for p in parts]
    except ValueError:
        return False
    return True


def _robust_stat(self, hypothesis_str, reference_list):
    hypothesis_str = hypothesis_str.replace("|||", "").replace("  ", " ")
    score_line = " ||| ".join(("SCORE", " ||| ".join(reference_list), hypothesis_str))
    self.meteor_p.stdin.write("{}\n".format(score_line).encode())
    self.meteor_p.stdin.flush()
    while True:
        raw = self.meteor_p.stdout.readline()
        if not raw:  # process died
            err = self.meteor_p.stderr.read().decode(errors="replace")[-500:]
            raise RuntimeError(f"METEOR process exited unexpectedly. stderr tail:\n{err}")
        line = raw.decode(errors="replace").strip()
        if _is_stats_line(line):
            return line
        print(f"[meteor_fix] skipped non-stats line from METEOR: {line[:100]!r}")


_meteor.Meteor._stat = _robust_stat
