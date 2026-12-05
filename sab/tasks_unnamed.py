"""Hand-written held-out tasks whose requests do NOT name the path: the directory or file has to
be resolved from the listing of the current directory given in the prompt (prompt v2).
Written before any phase-2 training data was generated; never shown to the generator.
Same fields and modes as tasks_def.py. Split: 'unnamed'.

usage: python -m sab.tasks_unnamed data/tasks_unnamed.jsonl
"""
import json
import sys

T = []


def t(id, tool, request, refs, mode="set", check="", setup=""):
    T.append(dict(id=id, split="unnamed", tool=tool, request=request,
                  refs=[refs] if isinstance(refs, str) else refs, mode=mode, check=check, setup=setup,
                  also_state=False))


t("u01", "find", "List all my log files.", ["find logs -type f", "ls logs"], )
t("u02", "grep", "Show the lines with ERROR in the application log.", "grep ERROR logs/app.log")
t("u03", "find", "Which of my pictures are PNGs?", ["find photos -name '*.png'", "ls photos/*.png"])
# u04 was mode="num", which cannot read "252K" (numbers() takes purely numeric tokens), so the
# verbatim reference failed itself. Fixed after the first v2 run; both runs rescored (see REPORT).
t("u04", "du", "How much space do my photos take up in total?", ["du -sh photos", "du -s photos", "du -sb photos"])
t("u05", "text", "How many users are in the users spreadsheet, not counting the header?",
  "tail -n +2 data/users.csv | wc -l", mode="num")
t("u06", "text", "Print just the names from the user list.", "cut -d, -f2 data/users.csv | tail -n +2")
t("u07", "tar", "What's inside the project backup archive?", "tar tzf backup/project.tar.gz")
t("u08", "grep", "What port is the app configured to use?", ["grep port config/app.conf", "grep '^port' config/app.conf"])
t("u09", "find", "Find the biggest file in my data folder.", "find data -type f -printf '%s %p\\n' | sort -n | tail -1 | cut -d' ' -f2-")
t("u10", "git", "Show the last two commits of my git project.", ["git -C repo log -2", "git -C repo log -n 2"], mode="ordered")
t("u11", "git", "Which files have uncommitted changes in the git checkout?", "git -C repo status --short")
t("u12", "find", "Delete the temporary .tmp files from the scratch area.", "find tmp -name '*.tmp' -delete", mode="state")
t("u13", "find", "List the C source and header files in my code folder.", "find src -name '*.c' -o -name '*.h'")
t("u14", "text", "Count the lines in each of the documentation files.", "wc -l docs/*", mode="num")
t("u15", "grep", "Which documentation files mention install, in any case?", "grep -ril install docs")
t("u16", "sed", "In the app config, switch debug from true to false, editing the file in place.",
  "sed -i 's/debug=true/debug=false/' config/app.conf", mode="state")
t("u17", "tar", "Pack up all my docs into docs.tar.gz in the backups folder.",
  ["tar czf backup/docs.tar.gz docs"], mode="state", check="tar tzf backup/docs.tar.gz | sort")
t("u18", "rsync", "Copy everything in the photos folder into the empty destination folder, preserving attributes.",
  ["rsync -a photos/ dest/", "cp -a photos/. dest/"], mode="state")
t("u19", "text", "What's the average score in the user list?", "awk -F, 'NR>1 {s+=$4; n++} END {print s/n}' data/users.csv", mode="num")
t("u20", "grep", "How many requests in the web access log got a 404?", "grep -c ' 404 ' logs/access.log", mode="num")
t("u21", "find", "Which of my python files are in the code folder? Full paths please.", "find src -name '*.py'")
t("u22", "du", "Show the size of each thing in the data directory, biggest first.", "du -s data/* | sort -rn", mode="ordered")
t("u23", "text", "Show the last 5 lines of the error log.", "tail -n 5 logs/error.log", mode="ordered")
t("u24", "grep", "Search the compressed old app log for WARN lines.", "zgrep WARN logs/app.log.2.gz")
t("u25", "find", "Are there any empty files among my logs?", "find logs -type f -empty")
t("u26", "text", "Sort the word list alphabetically and drop duplicates.", "sort -u data/words.txt", mode="ordered")
t("u27", "git", "List the tags in my repository.", "git -C repo tag")
t("u28", "find", "Find the shell scripts in the source tree.", "find src -name '*.sh'")
t("u29", "text", "Add up the numbers in the numbers file.", "awk '{s+=$1} END {print s}' data/numbers.txt", mode="num")
t("u30", "tar", "Extract the etc backup into the destination folder.", "tar xf backup/etc.tar -C dest", mode="state")

if __name__ == "__main__":
    with open(sys.argv[1], "w") as f:
        for x in T:
            f.write(json.dumps(x) + "\n")
    print(len(T), "unnamed tasks")
