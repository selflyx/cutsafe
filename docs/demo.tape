# Records docs/demo.gif and docs/demo.mp4 from a real run of `python -B demo.py`.
# Needs vhs (github.com/charmbracelet/vhs) and Python 3.10+. From the repo root: vhs docs/demo.tape
Output docs/demo.gif
Output docs/demo.mp4

Require python

Set FontSize 20
Set Width 1200
Set Height 900
Set Padding 30
Set Framerate 10

# Pacing only: seconds between scenes, so the output can be read.
Env DEMO_PAUSE "7.5"
Env PYTHONDONTWRITEBYTECODE "1"

Type "python -B demo.py"
Sleep 1s
Enter
Sleep 58s
