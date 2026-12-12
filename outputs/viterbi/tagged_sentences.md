# Tagged sentences

## Sentence 1: mes16a3.htm #1

**Sentence:** ለኢትዮጵያ አዲስ አመትና መስቀል ደመራን ለማየት 2ሺ 356 ቱሪስቶች ሀገር ቤት ገቡ ።
**Token boundaries:** `["ለኢትዮጵያ", "አዲስ", "አመትና", "መስቀል", "ደመራን", "ለማየት", "2ሺ 356", "ቱሪስቶች", "ሀገር", "ቤት", "ገቡ", "።"]`

| Word | Predicted tag | Is_UNK |
|---|---|---|
| ለኢትዮጵያ | NP | False |
| አዲስ | ADJ | False |
| አመትና | NC | False |
| መስቀል | N | False |
| ደመራን `<UNK>` | N | True |
| ለማየት | VP | False |
| 2ሺ 356 `<UNK>` | NP | True |
| ቱሪስቶች | N | False |
| ሀገር | N | False |
| ቤት | N | False |
| ገቡ `<UNK>` | V | True |
| ። | PUNC | False |

Gold tags: NP ADJ NC N N NP NUMCR N N N V PUNC
Predicted tags: NP ADJ NC N N VP NP N N N V PUNC

## Sentence 2: tik23a10.htm #1

**Sentence:** እነ አቶ ተወልደ ወልደማርያም ህወሀት ላይ ያቀረቡት ክስ ውድቅ ሆነ ።
**Token boundaries:** `["እነ አቶ", "ተወልደ", "ወልደማርያም", "ህወሀት", "ላይ", "ያቀረቡት", "ክስ", "ውድቅ", "ሆነ", "።"]`

| Word | Predicted tag | Is_UNK |
|---|---|---|
| እነ አቶ | ADJP | False |
| ተወልደ `<UNK>` | N | True |
| ወልደማርያም | N | False |
| ህወሀት | N | False |
| ላይ | PREP | False |
| ያቀረቡት | VREL | False |
| ክስ | N | False |
| ውድቅ | ADJ | False |
| ሆነ | AUX | False |
| ። | PUNC | False |

Gold tags: ADJ N N N PREP VP N ADJ V PUNC
Predicted tags: ADJP N N N PREP VREL N ADJ AUX PUNC

## Sentence 3: hed04a7.htm #1

**Sentence:** በሶማሌ ክልል 11 ተሽከርካሪዎችና አምቡላንሶች ለጤና ተቋማት ተከፋፈሉ ።
**Token boundaries:** `["በሶማሌ", "ክልል", "11", "ተሽከርካሪዎችና", "አምቡላንሶች", "ለጤና", "ተቋማት", "ተከፋፈሉ", "።"]`

| Word | Predicted tag | Is_UNK |
|---|---|---|
| በሶማሌ | NP | False |
| ክልል | N | False |
| 11 | NUMCR | False |
| ተሽከርካሪዎችና `<UNK>` | N | True |
| አምቡላንሶች `<UNK>` | VP | True |
| ለጤና | NP | False |
| ተቋማት | N | False |
| ተከፋፈሉ `<UNK>` | V | True |
| ። | PUNC | False |

Gold tags: NP N NUMCR NC N NP N V PUNC
Predicted tags: NP N NUMCR N VP NP N V PUNC
