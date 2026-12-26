"""the set-ups of the scripted comparison: SCEN WINDOW MODE"""
for w in 32768, 65536, 131072, 204800:
    for s in "words digits read big write multi".split(): print(s, w, "known")
print("""words 32768 unknown
digits 32768 unknown
words 65536 unknown
digits 65536 unknown
words 131072 unknown
digits 131072 unknown
write 131072 unknown
multi 131072 remote
digits 131072 remote
multi 65536 remoteunk
multi 65536 anthropic
multi 204800 anthropic
words 131072 anthropic
multi 1048576 known
big 1048576 known
digits 1048576 known""")
