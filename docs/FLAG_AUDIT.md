# Audit of the 62 round 3 false flags

The round 3 code gave 59 teacher-mode and 3 learner-mode flags on 8 certified reciters × the 16 evaluation ayat (leave-one-reciter-out). Each one was looked at as a Praat (Parselmouth) spectrogram with formant tracks, intensity, low-band energy and the aligner's segments, next to its measurements, and given one cause. **They were not listened to: the audit was done by Claude, which cannot hear audio.** The images are in the project files under `tajweed-assessor/validation-results/round5/flag_audit/png/` (`f01.png` to `f62.png`), with the working notes in `notes.md`.

With the final system (leave-one-reciter-out within the 21 tuning reciters), **none of the 62 places gives a flag or an "unsure" note**.

| Cause | Teacher mode | Learner mode |
|---|---|---|
| measurement | 41 | 3 |
| permitted variant | 13 | 0 |
| alignment | 4 | 0 |
| rule | 1 | 0 |
| **all** | **59** | **3** |

## What went wrong, by kind

| Cause | What went wrong | Flags | Fix at the source |
|---|---|---|---|
| measurement | burst prominence | 8 | Burst prominence is no longer used for a verdict; qalqalah is noted only by the second detector, as unsure |
| measurement | echo length | 8 | Echo length is no longer used for a verdict |
| measurement | harakah unit on a held sound | 5 | Held sounds and doubled consonants are judged against the pooled reciters; ghunnah, ikhfa and long madd in plain seconds |
| measurement | formant tracking | 4 | F2 is no longer used for a verdict; tafkhim and tarqiq are noted only by the second detector, as unsure |
| measurement | echo runs into the next sound | 4 | Echo length is no longer used for a verdict |
| measurement | A1-P0 of the preceding vowel | 3 | A1-P0 is no longer used for a verdict |
| measurement | F2 taken over the whole vowel | 3 | F2 is no longer used for a verdict |
| measurement | nasal murmur band edge | 2 | The murmur index is no longer used for a verdict; ikhfa is judged on the length of the nasal |
| measurement | F2 of /u/ | 2 | F2 is no longer used for a verdict |
| measurement | speaker F2 reference | 2 | F2 is no longer used for a verdict |
| measurement | murmur model before a fricative | 1 | The murmur index is no longer used for a verdict |
| measurement | burst measure on jim | 1 | Burst prominence is no longer used for a verdict |
| measurement | harakah unit in 40 ms steps | 1 | Boundaries corrected to 5 ms landmarks; the unit is shrunk towards the pool tempo |
| permitted variant | madd before a pause, between two permitted lengths | 10 | One pooled range for everything certified reciters do before a pause, from 2 to 6 counts with no gaps |
| permitted variant | stop inside the ayah | 3 | Reading plan: a stopped word is judged in its waqf form and no rule links two words across a stop |
| alignment | phrase repeated after a stop | 2 | Reading plan: breath groups are matched to the text and the last reading of a word is the one judged |
| alignment | segment end inside the pause | 1 | Each breath group is aligned on its own audio, so a sound cannot extend into a pause; boundaries moved to landmarks |
| alignment | vowel to nasal boundary late | 1 | Landmark boundary correction (and F2 is no longer used for a verdict) |
| rule | upper limit on ghunnah | 1 | A long sound is flagged only beyond every certified value by a margin; the pool now holds 21 reciters |

## Every flag

Mode T is teacher, L is learner. Flags 60 to 62 are the learner-mode copies of 37, 40 and 47.

| # | Mode | Reciter | Ayah | Word | Rule / failure | Cause | What the spectrogram shows |
|---|---|---|---|---|---|---|---|
| 1 | T | Minshawy | 112:1 | ٱللَّهُ | lam_jalalah / not_heavy | measurement | Back vowel after the heavy letter has F1 and F2 merged near 900 Hz; the tracker put F2 on a faint higher band |
| 2 | T | Minshawy | 112:2 | ٱللَّهُ | lam_jalalah / not_heavy | measurement | Back vowel after the heavy letter has F1 and F2 merged near 900 Hz; the tracker put F2 on a faint higher band |
| 3 | T | Husary | 114:1 | ٱلنَّاسِ | lam_shamsiyya / not_geminated | measurement | The sound is as long in ms as other reciters'; this reader's short vowels are long, so dividing by them made it look short |
| 4 | T | Muhammad Ayyoub | 114:5 | ٱلنَّاسِ | madd_arid / too_long | permitted variant | Clean vowel with correct boundaries, between 2 and 4 or between 4 and 6 counts; the scorer left gaps between the three lengths |
| 5 | T | Abdul Basit | 114:1 | ٱلنَّاسِ | madd_arid / too_short | permitted variant | Clean vowel with correct boundaries, between 2 and 4 or between 4 and 6 counts; the scorer left gaps between the three lengths |
| 6 | T | Abdullah Basfar | 5:109 | ٱلْغُيُوبِ | madd_arid / too_short | permitted variant | Clean vowel with correct boundaries, between 2 and 4 or between 4 and 6 counts; the scorer left gaps between the three lengths |
| 7 | T | Abdullah Basfar | 114:2 | ٱلنَّاسِ | madd_arid / too_short | permitted variant | Clean vowel with correct boundaries, between 2 and 4 or between 4 and 6 counts; the scorer left gaps between the three lengths |
| 8 | T | Abdullah Basfar | 114:3 | ٱلنَّاسِ | madd_arid / too_short | permitted variant | Clean vowel with correct boundaries, between 2 and 4 or between 4 and 6 counts; the scorer left gaps between the three lengths |
| 9 | T | Husary | 114:2 | ٱلنَّاسِ | madd_arid / too_short | permitted variant | Clean vowel with correct boundaries, between 2 and 4 or between 4 and 6 counts; the scorer left gaps between the three lengths |
| 10 | T | Husary | 114:3 | ٱلنَّاسِ | madd_arid / too_short | permitted variant | Clean vowel with correct boundaries, between 2 and 4 or between 4 and 6 counts; the scorer left gaps between the three lengths |
| 11 | T | Husary | 114:6 | وَٱلنَّاسِ | madd_arid / too_short | permitted variant | Clean vowel with correct boundaries, between 2 and 4 or between 4 and 6 counts; the scorer left gaps between the three lengths |
| 12 | T | Minshawy | 114:1 | ٱلنَّاسِ | madd_arid / too_short | permitted variant | Clean vowel with correct boundaries, between 2 and 4 or between 4 and 6 counts; the scorer left gaps between the three lengths |
| 13 | T | Minshawy | 114:6 | وَٱلنَّاسِ | madd_arid / too_short | permitted variant | Clean vowel with correct boundaries, between 2 and 4 or between 4 and 6 counts; the scorer left gaps between the three lengths |
| 14 | T | Ayman Sowaid | 5:109 | لَنَآ | madd_munfasil / too_short (both detectors) | permitted variant | The reader stops on «لَنَآ» (silence of 0.6 to 1.9 s), which makes it a natural madd of 2 counts |
| 15 | T | Minshawy | 5:109 | لَنَآ | madd_munfasil / too_short (both detectors) | permitted variant | The reader stops on «لَنَآ» (silence of 0.6 to 1.9 s), which makes it a natural madd of 2 counts |
| 16 | T | Hudhaify | 5:109 | لَنَآ | madd_munfasil / too_short_severe (phonemes detector) | alignment | The reader stops, goes back to «قَالُوا۟» and repeats; the aligner assumed the text once and squeezed the first pass into one vowel |
| 17 | T | Husary | 5:109 | لَنَآ | madd_munfasil / too_short_severe (both detectors) | permitted variant | The reader stops on «لَنَآ» (silence of 0.6 to 1.9 s), which makes it a natural madd of 2 counts |
| 18 | T | Hudhaify | 5:109 | لَا | madd_tabii / too_long | alignment | The reader stops, goes back to «قَالُوا۟» and repeats; the aligner assumed the text once and squeezed the first pass into one vowel |
| 19 | T | Alafasy | 5:109 | أُجِبْتُمْ | meem_izhar_shafawi / ghunnah_extended | alignment | The meem ends at 7.30 to 7.45 s and the reader then stops; its segment ran to 7.66 s |
| 20 | T | Abdul Basit | 5:109 | أَنتَ | noon_ikhfa / no_nasal | measurement | Clear steady nasal of 690 to 760 ms; its energy sits at 450 to 700 Hz, just above the fixed 400 Hz band |
| 21 | T | Abdul Basit | 113:2 | مِن | noon_ikhfa / no_nasal | measurement | Nasal plainly there (640 to 760 ms); the measure was taken on the vowel before it |
| 22 | T | Abdullah Basfar | 5:109 | أَنتَ | noon_ikhfa / no_nasal | measurement | Nasal plainly there (640 to 760 ms); the measure was taken on the vowel before it |
| 23 | T | Husary | 113:3 | وَمِن | noon_ikhfa / no_nasal | measurement | Clear steady nasal of 690 to 760 ms; its energy sits at 450 to 700 Hz, just above the fixed 400 Hz band |
| 24 | T | Husary | 113:4 | وَمِن | noon_ikhfa / no_nasal | measurement | Ikhfa before shin is a nasalised vocoid with formants, not a closed-mouth murmur |
| 25 | T | Minshawy | 113:5 | وَمِن | noon_ikhfa / no_nasal | measurement | Nasal plainly there (640 to 760 ms); the measure was taken on the vowel before it |
| 26 | T | Alafasy | 113:2 | مِن | noon_ikhfa / too_long | rule | The nasal really lasts 1.09 s: a long melodic ghunnah by a certified reciter |
| 27 | T | Husary | 113:2 | مِن | noon_ikhfa / too_short | measurement | The sound is as long in ms as other reciters'; this reader's short vowels are long, so dividing by them made it look short |
| 28 | T | Husary | 113:4 | وَمِن | noon_ikhfa / too_short | measurement | The sound is as long in ms as other reciters'; this reader's short vowels are long, so dividing by them made it look short |
| 29 | T | Husary | 114:4 | مِن | noon_ikhfa / too_short | measurement | The sound is as long in ms as other reciters'; this reader's short vowels are long, so dividing by them made it look short |
| 30 | T | Abdullah Basfar | 112:1 | أَحَدٌ | qalqalah_kubra / no_burst | measurement | Closure then a 130 to 200 ms release: a normal strong qalqalah. Prominence was burst minus the level just after it, negative when the echo is louder |
| 31 | T | Abdullah Basfar | 112:3 | يُولَدْ | qalqalah_kubra / no_burst | measurement | Closure then a 130 to 200 ms release: a normal strong qalqalah. Prominence was burst minus the level just after it, negative when the echo is louder |
| 32 | T | Abdullah Basfar | 113:3 | وَقَبَ | qalqalah_kubra / no_burst | measurement | Closure then a 130 to 200 ms release: a normal strong qalqalah. Prominence was burst minus the level just after it, negative when the echo is louder |
| 33 | T | Alafasy | 113:1 | ٱلْفَلَقِ | qalqalah_kubra / no_burst | measurement | Closure then a 130 to 200 ms release: a normal strong qalqalah. Prominence was burst minus the level just after it, negative when the echo is louder |
| 34 | T | Ayman Sowaid | 112:2 | ٱلصَّمَدُ | qalqalah_kubra / no_burst | measurement | Closure then a 130 to 200 ms release: a normal strong qalqalah. Prominence was burst minus the level just after it, negative when the echo is louder |
| 35 | T | Ayman Sowaid | 113:2 | خَلَقَ | qalqalah_kubra / no_burst | measurement | Closure then a 130 to 200 ms release: a normal strong qalqalah. Prominence was burst minus the level just after it, negative when the echo is louder |
| 36 | T | Husary | 113:4 | ٱلْعُقَدِ | qalqalah_kubra / no_burst | measurement | Closure then a 130 to 200 ms release: a normal strong qalqalah. Prominence was burst minus the level just after it, negative when the echo is louder |
| 37 | T | Abdullah Basfar | 112:1 | أَحَدٌ | qalqalah_kubra / vowelled_release | measurement | Normal release of 100 to 200 ms at a stop; the reference was mostly 0 ms because the voicing tracker failed on the other reciters |
| 38 | T | Abdullah Basfar | 112:2 | ٱلصَّمَدُ | qalqalah_kubra / vowelled_release | measurement | Normal release of 100 to 200 ms at a stop; the reference was mostly 0 ms because the voicing tracker failed on the other reciters |
| 39 | T | Abdullah Basfar | 112:4 | أَحَدٌۢ | qalqalah_kubra / vowelled_release | measurement | Normal release of 100 to 200 ms at a stop; the reference was mostly 0 ms because the voicing tracker failed on the other reciters |
| 40 | T | Abdullah Basfar | 113:2 | خَلَقَ | qalqalah_kubra / vowelled_release | measurement | Normal release of 100 to 200 ms at a stop; the reference was mostly 0 ms because the voicing tracker failed on the other reciters |
| 41 | T | Abdullah Basfar | 113:5 | حَسَدَ | qalqalah_kubra / vowelled_release | measurement | Normal release of 100 to 200 ms at a stop; the reference was mostly 0 ms because the voicing tracker failed on the other reciters |
| 42 | T | Ayman Sowaid | 112:3 | يُولَدْ | qalqalah_kubra / vowelled_release | measurement | Normal release of 100 to 200 ms at a stop; the reference was mostly 0 ms because the voicing tracker failed on the other reciters |
| 43 | T | Ayman Sowaid | 112:3 | يَلِدْ | qalqalah_sughra / no_burst | measurement | Closure then a 130 to 200 ms release: a normal strong qalqalah. Prominence was burst minus the level just after it, negative when the echo is louder |
| 44 | T | Muhammad Ayyoub | 5:109 | يَجْمَعُ | qalqalah_sughra / no_burst | measurement | Jim sakinah is an affricate with no clean burst |
| 45 | T | Abdul Basit | 5:109 | يَجْمَعُ | qalqalah_sughra / vowelled_release | measurement | The "echo" was voicing that continues through the following voiced consonant |
| 46 | T | Ayman Sowaid | 112:3 | يَلِدْ | qalqalah_sughra / vowelled_release | measurement | The "echo" was voicing that continues through the following voiced consonant |
| 47 | T | Minshawy | 5:109 | أُجِبْتُمْ | qalqalah_sughra / vowelled_release | measurement | The "echo" was voicing that continues through the following voiced consonant |
| 48 | T | Ayman Sowaid | 5:109 | ٱلرُّسُلَ | ra_tafkhim_tarqiq / not_heavy | measurement | F2 of /u/ is low after any consonant, and the reader's own reference came from 2 or 3 vowels |
| 49 | T | Minshawy | 113:1 | بِرَبِّ | ra_tafkhim_tarqiq / not_heavy | measurement | Back vowel after the heavy letter has F1 and F2 merged near 900 Hz; the tracker put F2 on a faint higher band |
| 50 | T | Minshawy | 114:1 | بِرَبِّ | ra_tafkhim_tarqiq / not_heavy | measurement | The z score against the reader's own vowels is unstable in a short ayah (2 or 3 vowels) |
| 51 | T | Alafasy | 113:3 | شَرِّ | ra_tafkhim_tarqiq / not_light | measurement | F2 is right at the consonant release and then glides to the next letter; the median over the vowel misses it |
| 52 | T | Alafasy | 114:5 | صُدُورِ | ra_tafkhim_tarqiq / not_light | alignment | The /i/ after ra is light for 80 ms, then the nasal begins; the boundary was 80 ms late, so half the F2 was taken in the nasal |
| 53 | T | Minshawy | 113:4 | شَرِّ | ra_tafkhim_tarqiq / not_light | measurement | The z score against the reader's own vowels is unstable in a short ayah (2 or 3 vowels) |
| 54 | T | Abdul Basit | 113:4 | ٱلنَّفَّـٰثَـٰتِ | shaddah / not_geminated | measurement | The sound is as long in ms as other reciters'; this reader's short vowels are long, so dividing by them made it look short |
| 55 | T | Minshawy | 113:1 | بِرَبِّ | shaddah / not_geminated | measurement | Closure of 280 ms with a clear burst; the unit moved by one 40 ms frame between ayat |
| 56 | T | Ayman Sowaid | 5:109 | قَالُوا۟ | tafkhim_istila / not_heavy | measurement | Back vowel after the heavy letter has F1 and F2 merged near 900 Hz; the tracker put F2 on a faint higher band |
| 57 | T | Ayman Sowaid | 5:109 | ٱلْغُيُوبِ | tafkhim_istila / not_heavy | measurement | F2 is right at the consonant release and then glides to the next letter; the median over the vowel misses it |
| 58 | T | Minshawy | 114:1 | قُلْ | tafkhim_istila / not_heavy | measurement | F2 of /u/ is low after any consonant, and the reader's own reference came from 2 or 3 vowels |
| 59 | T | Hudhaify | 112:2 | ٱلصَّمَدُ | tafkhim_itbaq / not_heavy | measurement | F2 is right at the consonant release and then glides to the next letter; the median over the vowel misses it |
| 60 | L | Abdullah Basfar | 112:1 | أَحَدٌ | qalqalah_kubra / vowelled_release | measurement | Normal release of 100 to 200 ms at a stop; the reference was mostly 0 ms because the voicing tracker failed on the other reciters |
| 61 | L | Abdullah Basfar | 113:2 | خَلَقَ | qalqalah_kubra / vowelled_release | measurement | Normal release of 100 to 200 ms at a stop; the reference was mostly 0 ms because the voicing tracker failed on the other reciters |
| 62 | L | Minshawy | 5:109 | أُجِبْتُمْ | qalqalah_sughra / vowelled_release | measurement | The "echo" was voicing that continues through the following voiced consonant |

## Flags on certified reciters since round 5

The round 5 system has been tested twice on reciters it had never seen (20 from EveryAyah, 30 from mp3quran.net). On the planned ayat it raised no flag in either test. On the wider set of 28 ayat it raised these, all in teacher mode, all at a six-count madd:

| Test | Reciter | Ayah | Word | Rule / failure | Cause | What the spectrogram shows |
|---|---|---|---|---|---|---|
| 1 | Nasser al-Qatami | 2:1 | الٓمٓ | madd_lazim_harfi / too_short | alignment | The /iː/ of mīm lasts about 2.9 s. The aligner ended it after 1.0 s and gave the rest to the /m/ |
| 1, with the unfound words put back | Hani ar-Rifaʿi | 1:7 | ٱلضَّآلِّينَ | madd_lazim_kalimi / too_short | alignment | The vowel is held for about 1.9 s. The aligner ended it after 1.05 s and gave the rest to the /l/ |
| 2 | Ibrahim Al-Asiri | 2:1 | الٓمٓ | meem_idgham_mithlayn / too_long | alignment | The /aː/ of lām is held for about 3.2 s and the merged meem for about 1 s. The aligner ended the vowel after 0.92 s and gave the rest to the meem (3.44 s) |

In all three the model writes the letters of the madd within the first second and nothing more until the next consonant, and the aligner places the boundary inside that blank stretch. From commit `d9b99ff` the stretch is kept with both sounds, and a length flag stands only if it holds wherever in the stretch the boundary is. With that step none of the three is a flag: each is listed as "unsure". The first two were known when the step was written. The third was found by the second test, which was run after the step was frozen.
