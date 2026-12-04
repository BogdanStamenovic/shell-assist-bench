"""Hand-written task set. Split 'test' is held out: never trained on, never shown to
the data generator, never used to pick hyperparameters. Split 'seed' is the dev slice
(base-model selection, prompt sanity checks, style examples for the generator).

Comparison modes (see score.py):
  set      stdout compared as a multiset of normalised lines (order-free)
  ordered  stdout compared line by line after normalisation
  num      the list of numbers in stdout is compared (tolerant to formatting)
  state    the resulting file tree (paths, types, modes, content hashes) is compared
  equiv    NOT executed (systemctl needs a live systemd): normalised command equivalence
A task with `check` runs the candidate, discards its stdout, then runs `check` and
compares that output instead (used where the artefact bytes are non-deterministic,
e.g. gzip headers and git commit hashes carry timestamps).
`refs` is a list: matching any one reference counts as success.
"""

T = []


def t(id, split, tool, request, refs, mode="set", check="", setup="", also_state=False):
    if isinstance(refs, str):
        refs = [refs]
    T.append(dict(id=id, split=split, tool=tool, request=request, refs=refs, mode=mode,
                  check=check, setup=setup, also_state=also_state))


# ---------------------------------------------------------------- find
t("f01", "test", "find", "List every Python file under src.", "find src -name '*.py'")
t("f02", "test", "find", "Find all regular files under the current directory that are larger than 1 MB.", "find . -type f -size +1M")
t("f03", "test", "find", "Find empty files and empty directories in the current directory tree.", "find . -empty")
t("f04", "test", "find", "Find files under docs whose name ends in .txt, ignoring case.", "find docs -iname '*.txt'")
t("f05", "test", "find", "Find all regular files in the current directory tree that were last modified more than 30 days ago.", "find . -type f -mtime +30")
t("f06", "test", "find", "Find directories named cache anywhere under the current directory.", "find . -type d -name cache")
t("f07", "test", "find", "List the .log files directly in logs, without descending into subdirectories.", "find logs -maxdepth 1 -name '*.log'")
t("f08", "test", "find", "Find all JPEG images under photos, whether the extension is .jpg or .JPG.", "find photos -iname '*.jpg'")
t("f09", "test", "find", "Delete all .tmp files anywhere under tmp.", "find tmp -name '*.tmp' -delete", mode="state")
t("f10", "test", "find", "Find the executable regular files under src.", ["find src -type f -executable", "find src -type f -perm -u+x"])
t("f11", "test", "find", "Count how many regular files are under src.", "find src -type f | wc -l", mode="num")
t("f12", "test", "find", "List regular files whose name starts with a dot anywhere in the current tree, but skip everything inside repo/.git.",
  "find . -path ./repo/.git -prune -o -type f -name '.*' -print")
t("f13", "test", "find", "Find the .py files under src that contain the word TODO and print just their paths.",
  ["find src -name '*.py' -exec grep -l TODO {} +", "grep -rl TODO --include='*.py' src"])
t("f14", "test", "find", "Find files in data that are bigger than 500 KB but smaller than 2 MB.", "find data -type f -size +500k -size -2048k")
t("f15", "test", "find", "Remove the empty directories under photos and tmp.", "find photos tmp -type d -empty -delete", mode="state")
t("f16", "test", "find", "List regular files modified in the last 7 days in the current tree, but don't look inside the repo directory.",
  "find . -path ./repo -prune -o -type f -mtime -7 -print")
t("fs1", "seed", "find", "Find all .md files under docs.", "find docs -name '*.md'")
t("fs2", "seed", "find", "Find files named exactly app.conf anywhere below the current directory.", "find . -type f -name app.conf")
t("fs3", "seed", "find", "List all directories under src, including src itself.", "find src -type d")
t("fs4", "seed", "find", "Find regular files larger than 10 MB in the current tree.", "find . -type f -size +10M")
t("fs5", "seed", "find", "Delete the .o files under tmp.", "find tmp -name '*.o' -delete", mode="state")
t("fs6", "seed", "find", "Find regular files under logs modified in the last 2 days.", "find logs -type f -mtime -2")

# ---------------------------------------------------------------- tar
t("a01", "test", "tar", "List the contents of backup/project.tar.gz.", "tar tzf backup/project.tar.gz")
t("a02", "test", "tar", "Extract backup/project.tar.gz into the dest directory.", "tar xzf backup/project.tar.gz -C dest", mode="state")
t("a03", "test", "tar", "Create a gzip-compressed archive named docs.tar.gz containing the docs directory.", "tar czf docs.tar.gz docs",
  check="gzip -t docs.tar.gz && tar tzf docs.tar.gz | sort")
t("a04", "test", "tar", "Extract only project/notes.txt from backup/project.tar.gz into the current directory.",
  "tar xzf backup/project.tar.gz project/notes.txt", mode="state")
t("a05", "test", "tar", "Create a bzip2-compressed tarball logs.tar.bz2 of the logs directory.", "tar cjf logs.tar.bz2 logs",
  check="bzip2 -t logs.tar.bz2 && tar tjf logs.tar.bz2 | sort")
t("a06", "test", "tar", "Show a verbose listing (permissions, owner, size, date) of the files in backup/etc.tar.", "tar tvf backup/etc.tar", mode="ordered")
t("a07", "test", "tar", "Extract backup/etc.tar into dest, stripping the leading etc/ directory from the paths.",
  "tar xf backup/etc.tar -C dest --strip-components=1", mode="state")
t("a08", "test", "tar", "Archive the src directory into src.tar.gz, excluding all .c files.", "tar czf src.tar.gz --exclude='*.c' src",
  check="gzip -t src.tar.gz && tar tzf src.tar.gz | sort")
t("a09", "test", "tar", "Create an xz-compressed archive config.tar.xz of the config directory.", "tar cJf config.tar.xz config",
  check="xz -t config.tar.xz && tar tJf config.tar.xz | sort")
t("a10", "test", "tar", "Append docs/notes.txt to the existing uncompressed archive backup/etc.tar.", "tar rf backup/etc.tar docs/notes.txt",
  check="tar tf backup/etc.tar", mode="ordered")
t("as1", "seed", "tar", "List the files inside backup/etc.tar.", "tar tf backup/etc.tar")
t("as2", "seed", "tar", "Extract backup/etc.tar into the current directory.", "tar xf backup/etc.tar", mode="state")
t("as3", "seed", "tar", "Create an uncompressed tar archive photos.tar containing the photos directory.", "tar cf photos.tar photos",
  check="tar tf photos.tar | sort; od -An -c -j257 -N5 photos.tar")
t("as4", "seed", "tar", "Compress the data/archive directory into archive.tar.gz.", "tar czf archive.tar.gz data/archive",
  check="gzip -t archive.tar.gz && tar tzf archive.tar.gz | sort")

# ---------------------------------------------------------------- grep
t("g01", "test", "grep", "Show all lines containing ERROR in logs/app.log.", "grep ERROR logs/app.log", mode="ordered")
t("g02", "test", "grep", "Count the lines in logs/app.log that contain WARN.", "grep -c WARN logs/app.log", mode="num")
t("g03", "test", "grep", "Recursively list the files under src that contain TODO.", "grep -rl TODO src")
t("g04", "test", "grep", "Search docs recursively for 'todo', case-insensitively, showing file names and line numbers.", "grep -rin todo docs")
t("g05", "test", "grep", "Show the lines of config/app.conf that are neither comments nor empty.",
  ["grep -v '^#' config/app.conf | grep -v '^$'", "grep -Ev '^(#|$)' config/app.conf"], mode="ordered")
t("g06", "test", "grep", "Print the unique client IP addresses in logs/access.log that received a 404 response, one per line.",
  "awk '$9 == 404 {print $1}' logs/access.log | sort -u")
t("g07", "test", "grep", "Find the lines in logs/app.log that contain either 'timeout' or 'refused'.", "grep -E 'timeout|refused' logs/app.log", mode="ordered")
t("g08", "test", "grep", "Show each line matching 'slow query' in logs/app.log together with the line just before it.",
  "grep -B1 'slow query' logs/app.log", mode="ordered")
t("g09", "test", "grep", "List the .py files under src that do NOT contain the word import.",
  ["grep -rL import --include='*.py' src", "find src -name '*.py' -exec grep -L import {} +"])
t("g10", "test", "grep", "Show the lines of docs/guide.TXT that contain 'color' as a whole word.", "grep -w color docs/guide.TXT", mode="ordered")
t("g11", "test", "grep", "Count how many requests in logs/access.log got a 500 status.", "awk '$9 == 500' logs/access.log | wc -l", mode="num")
t("g12", "test", "grep", "Search the compressed log logs/app.log.2.gz for ERROR lines.", "zgrep ERROR logs/app.log.2.gz", mode="ordered")
t("g13", "test", "grep", "Extract every URL starting with http:// from the files in docs, printing only the URLs.",
  "grep -rhoE 'http://[^ ]+' docs")
t("g14", "test", "grep", "Which files in config contain 'port', ignoring case? Print just the file names.", "grep -ril port config")
t("gs1", "seed", "grep", "Show the lines containing 'login' in logs/app.log.", "grep login logs/app.log", mode="ordered")
t("gs2", "seed", "grep", "Count the ERROR lines in logs/error.log.", "grep -c ERROR logs/error.log", mode="num")
t("gs3", "seed", "grep", "Recursively search src for 'console.log' and show matching lines with file names.", "grep -rF 'console.log' src")
t("gs4", "seed", "grep", "Show the lines of data/users.csv that mention Belgrade.", "grep Belgrade data/users.csv", mode="ordered")
t("gs5", "seed", "grep", "List the files under docs that contain 'example.com'.", "grep -rl example.com docs")

# ---------------------------------------------------------------- sed
t("s01", "test", "sed", "Print logs/app.log with every 'ERROR' replaced by 'E'.", "sed 's/ERROR/E/g' logs/app.log", mode="ordered")
t("s02", "test", "sed", "Replace 'localhost' with '127.0.0.1' in config/app.conf, editing the file in place.",
  "sed -i 's/localhost/127.0.0.1/g' config/app.conf", mode="state")
t("s03", "test", "sed", "Print lines 10 through 20 of logs/app.log.", "sed -n '10,20p' logs/app.log", mode="ordered")
t("s04", "test", "sed", "Delete all comment lines (lines starting with #) from config/db.conf in place.", "sed -i '/^#/d' config/db.conf", mode="state")
t("s05", "test", "sed", "Print data/users.csv without its header line.", ["sed 1d data/users.csv"], mode="ordered")
t("s06", "test", "sed", "In config/app.conf, change the port line to port=9090, editing in place.", "sed -i 's/^port=.*/port=9090/' config/app.conf", mode="state")
t("s07", "test", "sed", "Print config/nginx.conf with the leading whitespace stripped from every line.", "sed 's/^[[:space:]]*//' config/nginx.conf", mode="ordered")
t("s08", "test", "sed", "In every .py file under src, replace 'print(' with 'log(' in place.",
  "find src -name '*.py' -exec sed -i 's/print(/log(/g' {} +", mode="state")
t("s09", "test", "sed", "In docs/notes.txt, replace http://example.com/old with https://example.com/new, editing in place.",
  "sed -i 's|http://example.com/old|https://example.com/new|g' docs/notes.txt", mode="state")
t("s10", "test", "sed", "Insert a line '# generated' at the very top of config/app.conf, in place.", "sed -i '1i # generated' config/app.conf", mode="state")
t("ss1", "seed", "sed", "Print the 3rd line of data/words.txt.", "sed -n 3p data/words.txt", mode="ordered")
t("ss2", "seed", "sed", "Replace every 'apple' with 'pear' in data/words.txt, in place.", "sed -i 's/apple/pear/g' data/words.txt", mode="state")
t("ss3", "seed", "sed", "Print docs/README.md with the empty lines removed.", "sed '/^$/d' docs/README.md", mode="ordered")
t("ss4", "seed", "sed", "Print config/app.conf with 'true' replaced by 'false'.", "sed 's/true/false/g' config/app.conf", mode="ordered")

# ---------------------------------------------------------------- du / sort
t("d01", "test", "du", "Show the total disk usage of the data directory in human-readable form.", "du -sh data")
t("d02", "test", "du", "Show the human-readable size of each item directly inside data, largest first.", "du -sh data/* | sort -rh", mode="ordered")
t("d03", "test", "du", "Print the paths of the 3 largest regular files (by size in bytes) under the current tree, largest first.",
  "find . -type f -printf '%s %p\\n' | sort -rn | head -3 | cut -d' ' -f2-", mode="ordered")
t("d04", "test", "du", "Show the human-readable disk usage of each subdirectory of the current directory, one level deep.",
  ["du -h --max-depth=1 .", "du -h -d 1 ."])
t("d05", "test", "du", "Sort data/numbers.txt numerically and remove duplicates.", ["sort -nu data/numbers.txt", "sort -n data/numbers.txt | uniq"], mode="ordered")
t("d06", "test", "du", "Print the total size in bytes of all .log files directly in logs, as one number.", "cat logs/*.log | wc -c", mode="num")
t("d07", "test", "du", "Sort data/users.csv by the score column (4th) in descending numeric order, skipping the header.",
  "tail -n +2 data/users.csv | sort -t, -k4,4 -nr", mode="ordered")
t("d08", "test", "du", "Count how many times each word appears in data/words.txt, most frequent first.", "sort data/words.txt | uniq -c | sort -rn")
t("d09", "test", "du", "Which subdirectory of the current directory uses the most disk space? Print just its name.",
  "du -s */ | sort -rn | head -1 | cut -f2")
t("ds1", "seed", "du", "Show the human-readable size of each file in logs.", "du -h logs/*")
t("ds2", "seed", "du", "Sort data/words.txt alphabetically.", "sort data/words.txt", mode="ordered")
t("ds3", "seed", "du", "Show the summarised disk usage of the photos directory in kilobytes.", "du -sk photos")

# ---------------------------------------------------------------- xargs
t("x01", "test", "xargs", "Find all .tmp files under tmp and delete them with xargs, safely handling odd file names.",
  "find tmp -name '*.tmp' -print0 | xargs -0 rm -f", mode="state")
t("x02", "test", "xargs", "Count the lines in every .py file under src, with a total at the end.", "find src -name '*.py' | xargs wc -l")
t("x03", "test", "xargs", "Using find and xargs, print the names of the .py files under src that contain 'import'.",
  "find src -name '*.py' -print0 | xargs -0 grep -l import")
t("x04", "test", "xargs", "Gzip every .log file directly in logs.", "find logs -maxdepth 1 -name '*.log' -print0 | xargs -0 gzip", mode="state")
t("x05", "test", "xargs", "Remove the execute permission from every .sh file under src.", "find src -name '*.sh' -exec chmod -x {} +", mode="state")
t("x06", "test", "xargs", "Copy every .md file from docs into dest.", "find docs -name '*.md' -exec cp {} dest/ \\;", mode="state")
t("x07", "test", "xargs", "Delete the regular files in tmp/cache that are older than 30 days.", "find tmp/cache -type f -mtime +30 -delete", mode="state")
t("x08", "test", "xargs", "For each .txt file in docs (names may contain spaces), print its line count, without a total line.",
  ["find docs -name '*.txt' -exec wc -l {} \\;", "find docs -name '*.txt' -print0 | xargs -0 -n1 wc -l"])
t("xs1", "seed", "xargs", "Delete all .o files under tmp using find and xargs.", "find tmp -name '*.o' | xargs rm -f", mode="state")
t("xs2", "seed", "xargs", "Count the lines in all .js files under src.", "find src -name '*.js' | xargs wc -l")
t("xs3", "seed", "xargs", "Find the .conf files in config and grep them for 'host'.", "find config -name '*.conf' | xargs grep host")

# ---------------------------------------------------------------- rsync
t("r01", "test", "rsync", "Use rsync to copy the docs directory itself into dest (so dest/docs exists), preserving attributes.",
  "rsync -a docs dest/", mode="state")
t("r02", "test", "rsync", "Sync the contents of src into dest (so dest/main.py exists), preserving permissions and times.",
  "rsync -a src/ dest/", mode="state")
t("r03", "test", "rsync", "Mirror config into dest/config, deleting files in dest/config that don't exist in config.",
  "rsync -a --delete config/ dest/config/", mode="state", setup="mkdir -p dest/config && echo stale > dest/config/stale.conf")
t("r04", "test", "rsync", "Copy the contents of src into dest with rsync, excluding all .py files.", "rsync -a --exclude='*.py' src/ dest/", mode="state")
t("r05", "test", "rsync", "Do a verbose dry run showing which files rsync would copy from docs/ to dest/, without changing anything.",
  "rsync -anv docs/ dest/", also_state=True)
t("r06", "test", "rsync", "Use rsync to copy only the .csv files directly in data into dest.",
  ["rsync -a --include='*.csv' --exclude='*' data/ dest/", "rsync -a data/*.csv dest/"], mode="state")
t("r07", "test", "rsync", "Sync the contents of logs into dest, skipping files larger than 10 KB.", "rsync -a --max-size=10k logs/ dest/", mode="state")
t("r08", "test", "rsync", "Copy the photos directory itself into dest with rsync, showing per-file progress.", "rsync -a --progress photos dest/", mode="state")
t("rs1", "seed", "rsync", "Copy the config directory itself into dest with rsync in archive mode.", "rsync -a config dest/", mode="state")
t("rs2", "seed", "rsync", "rsync the contents of docs into dest, verbosely.", "rsync -av docs/ dest/", mode="state")
t("rs3", "seed", "rsync", "Copy the contents of data into dest/data-backup with rsync, excluding the archive subdirectory.",
  "rsync -a --exclude=archive data/ dest/data-backup/", mode="state")

# ---------------------------------------------------------------- git
t("q01", "test", "git", "Show the last 3 commits in the repo directory, one line each.", "git -C repo log --oneline -3", mode="ordered")
t("q02", "test", "git", "List the local branches of the git repo in repo.", "git -C repo branch")
t("q03", "test", "git", "Show which files are modified or untracked in repo, in short format.", "git -C repo status --short")
t("q04", "test", "git", "Show the commits in repo authored by Bob, one line per commit.", "git -C repo log --oneline --author=Bob", mode="ordered")
t("q05", "test", "git", "List all tags in the repo directory.", "git -C repo tag")
t("q06", "test", "git", "Show the unstaged changes in repo's working tree as a diff.", "git -C repo diff", mode="ordered")
t("q07", "test", "git", "Print only the subject line of the most recent commit in repo.", "git -C repo log -1 --format=%s", mode="ordered")
t("q08", "test", "git", "In repo, stage all changes including untracked files and commit them with the message 'wip'.",
  "git -C repo add -A && git -C repo commit -m wip",
  check="git -C repo log -1 --format=%s; git -C repo status --porcelain; git -C repo show --name-only --format= HEAD")
t("q09", "test", "git", "Create a new branch called release in repo and switch to it.", "git -C repo checkout -b release",
  check="git -C repo branch --show-current; git -C repo branch")
t("q10", "test", "git", "List just the names of the files changed in the most recent commit of repo.",
  ["git -C repo show --name-only --format= HEAD", "git -C repo diff --name-only HEAD~1 HEAD"])
t("q11", "test", "git", "Discard the uncommitted changes to app.py in repo.", "git -C repo checkout -- app.py", mode="state")
t("q12", "test", "git", "Show the commit history of lib.py in repo, one line per commit.", "git -C repo log --oneline -- lib.py", mode="ordered")
t("q13", "test", "git", "How many commits are there in repo's current branch?", "git -C repo rev-list --count HEAD", mode="num")
t("q14", "test", "git", "Show who last modified each line of README.md in repo.", "git -C repo blame README.md", mode="ordered")
t("qs1", "seed", "git", "Show the git log of repo, one line per commit.", "git -C repo log --oneline", mode="ordered")
t("qs2", "seed", "git", "Print the name of the current branch in repo.", "git -C repo branch --show-current", mode="ordered")
t("qs3", "seed", "git", "List the files tracked by git in repo.", "git -C repo ls-files")
t("qs4", "seed", "git", "Show the full diff introduced by the last commit in repo.", "git -C repo show HEAD", mode="ordered")
t("qs5", "seed", "git", "Delete the hotfix branch in repo.", "git -C repo branch -d hotfix", check="git -C repo branch")

# ---------------------------------------------------------------- journalctl (fake journal bound at /var/log/journal)
t("j01", "test", "journalctl", "Show the logs of the nginx service.", "journalctl -u nginx", mode="ordered")
t("j02", "test", "journalctl", "Show only error-level and more severe messages from the current boot.", "journalctl -b -p err", mode="ordered")
t("j03", "test", "journalctl", "Show the journal from the previous boot.", "journalctl -b -1", mode="ordered")
t("j04", "test", "journalctl", "Show the last 20 lines of the system journal.", "journalctl -n 20", mode="ordered")
t("j05", "test", "journalctl", "Show the sshd service logs from the last hour.", "journalctl -u sshd --since '1 hour ago'", mode="ordered")
t("j06", "test", "journalctl", "Show the docker service's log, printing only the message text without timestamps or hostnames.",
  "journalctl -u docker -o cat", mode="ordered")
t("j07", "test", "journalctl", "Show the postgresql service logs with the newest entries first.", "journalctl -u postgresql -r", mode="ordered")
t("j08", "test", "journalctl", "Show nginx's error messages from the current boot only.", "journalctl -b -u nginx -p err", mode="ordered")
t("j09", "test", "journalctl", "Count how many log entries the cron service has produced.", "journalctl -u cron -o cat | wc -l", mode="num")
t("j10", "test", "journalctl", "Show sshd's logs from the current boot with ISO 8601 timestamps.", "journalctl -b -u sshd -o short-iso", mode="ordered")
t("js1", "seed", "journalctl", "Show the cron service logs.", "journalctl -u cron", mode="ordered")
t("js2", "seed", "journalctl", "Show the last 5 log lines of the docker service.", "journalctl -u docker -n 5", mode="ordered")
t("js3", "seed", "journalctl", "Show warnings and more severe messages from the journal.", "journalctl -p warning", mode="ordered")
t("js4", "seed", "journalctl", "Show journal entries from the last 2 hours.", "journalctl --since '2 hours ago'", mode="ordered")

# ---------------------------------------------------------------- systemctl (not executable in the sandbox)
t("c01", "test", "systemctl", "Check whether the sshd service is running.", ["systemctl is-active sshd", "systemctl status sshd"], mode="equiv")
t("c02", "test", "systemctl", "List all failed systemd units.", ["systemctl --failed", "systemctl list-units --failed", "systemctl list-units --state=failed"], mode="equiv")
t("c03", "test", "systemctl", "Show which unit files are enabled to start at boot.",
  ["systemctl list-unit-files --state=enabled", "systemctl list-unit-files --state=enabled --type=service"], mode="equiv")
t("c04", "test", "systemctl", "Show the unit file contents of nginx.service.", "systemctl cat nginx", mode="equiv")
t("c05", "test", "systemctl", "List all running services.", ["systemctl list-units --type=service --state=running", "systemctl --type=service --state=running"], mode="equiv")
t("c06", "test", "systemctl", "Check whether the docker service is enabled at boot.", "systemctl is-enabled docker", mode="equiv")
t("cs1", "seed", "systemctl", "Show the status of nginx.", "systemctl status nginx", mode="equiv")
t("cs2", "seed", "systemctl", "List all systemd timers.", ["systemctl list-timers", "systemctl list-timers --all"], mode="equiv")
t("cs3", "seed", "systemctl", "Show the dependencies of sshd.service.", "systemctl list-dependencies sshd", mode="equiv")

# ---------------------------------------------------------------- pacman (real local db, read-only bind)
t("p01", "test", "pacman", "List all explicitly installed packages.", ["pacman -Qe", "pacman -Qeq"])
t("p02", "test", "pacman", "List orphaned packages: installed as dependencies but no longer required by anything.", ["pacman -Qdt", "pacman -Qdtq"])
t("p03", "test", "pacman", "Which package owns /usr/bin/rsync?", "pacman -Qo /usr/bin/rsync")
t("p04", "test", "pacman", "Show detailed information about the installed bash package.", "pacman -Qi bash", mode="ordered")
t("p05", "test", "pacman", "List all files installed by the tar package.", ["pacman -Ql tar", "pacman -Qlq tar"])
t("p06", "test", "pacman", "How many packages are installed?", "pacman -Q | wc -l", mode="num")
t("p07", "test", "pacman", "List installed packages that did not come from the sync repositories (foreign/AUR packages).", ["pacman -Qm", "pacman -Qmq"])
t("p08", "test", "pacman", "Search the installed packages for ones whose name or description mentions 'python'.", "pacman -Qs python")
t("p09", "test", "pacman", "Show the installed version of the git package.", "pacman -Q git")
t("p10", "test", "pacman", "List explicitly installed packages that no other package requires.", ["pacman -Qet", "pacman -Qetq"])
t("ps1", "seed", "pacman", "List all installed packages.", ["pacman -Q", "pacman -Qq"])
t("ps2", "seed", "pacman", "Which package provides /usr/bin/grep?", "pacman -Qo /usr/bin/grep")
t("ps3", "seed", "pacman", "List the files installed by the sed package.", ["pacman -Ql sed", "pacman -Qlq sed"])
t("ps4", "seed", "pacman", "Show info about the installed git package.", "pacman -Qi git", mode="ordered")

# ---------------------------------------------------------------- text pipes (awk/cut/wc/head/tail)
t("m01", "test", "text", "Print the name column (2nd) of data/users.csv, skipping the header.", "tail -n +2 data/users.csv | cut -d, -f2", mode="ordered")
t("m02", "test", "text", "Sum the amount column of data/sales.csv.", "awk -F, 'NR>1 {s+=$2} END {print s}' data/sales.csv", mode="num")
t("m03", "test", "text", "Show the 5 most frequent client IP addresses in logs/access.log with their request counts.",
  "awk '{print $1}' logs/access.log | sort | uniq -c | sort -rn | head -5")
t("m04", "test", "text", "Count the lines, words and characters in docs/README.md.", "wc docs/README.md", mode="num")
t("m05", "test", "text", "Show the last 15 lines of logs/app.log.", "tail -n 15 logs/app.log", mode="ordered")
t("m06", "test", "text", "How many distinct cities appear in data/users.csv (ignore the header)?", "tail -n +2 data/users.csv | cut -d, -f3 | sort -u | wc -l", mode="num")
t("m07", "test", "text", "Show lines 5 to 8 of logs/access.log.", "sed -n 5,8p logs/access.log", mode="ordered")
t("m08", "test", "text", "Print the average of the score column in data/users.csv.", "awk -F, 'NR>1 {s+=$4; n++} END {print s/n}' data/users.csv", mode="num")
t("m09", "test", "text", "Count the requests per HTTP status code in logs/access.log.", "awk '{print $9}' logs/access.log | sort | uniq -c")
t("m10", "test", "text", "What is the length of the longest line in logs/app.log?", "wc -L < logs/app.log", mode="num")
t("ms1", "seed", "text", "Show the first 10 lines of logs/access.log.", "head -n 10 logs/access.log", mode="ordered")
t("ms2", "seed", "text", "Count the lines in data/words.txt.", "wc -l < data/words.txt", mode="num")
t("ms3", "seed", "text", "Print the unique words in data/words.txt.", "sort -u data/words.txt")

TASKS = T

if __name__ == "__main__":
    import collections
    import json
    import sys
    ids = [x["id"] for x in T]
    assert len(ids) == len(set(ids)), "duplicate id"
    c = collections.Counter((x["split"]) for x in T)
    print(c, collections.Counter((x["tool"], x["split"]) for x in T), file=sys.stderr)
    with open(sys.argv[1], "w") as f:
        for x in T:
            f.write(json.dumps(x) + "\n")
