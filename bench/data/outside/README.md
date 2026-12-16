# Write conversations for Nona's benchmark

Nona hides personal data in a message before the message goes to an AI assistant. To know how well it works,
we measure it on conversations where every piece of personal data is marked. Until now the project wrote all
of them itself, so they only hold the cases its authors thought of. **Yours will hold the ones they didn't.**

It takes about an hour: 20 short conversations in a text file.

## The one rule: nothing real

Everything you write is published with the project. So invent all of it.

- **People**: invented first name and surname combinations. Never a real person you know, never yourself.
- **Phone numbers**: type random digits in the usual shape (`22 123 456`, `06 12 34 56 78`). Not your number,
  not a friend's.
- **E-mails**: always at `example.com`, `example.org` or `example.net` (`sami.trabelsi@example.com`). These
  domains belong to no one. The tool refuses any other address, marked or not.
- **ID card numbers**: 8 random digits.
- **Cards, IBAN, RIB**: copy one from the list below. A real one carries a check digit that random digits
  don't have, so the tool refuses invented ones.

| Type | Values you can copy (write them with or without the spaces) |
|---|---|
| CARD | `4242 4242 4242 4242` `4111 1111 1111 1111` `5555 5555 5555 4444` `5105 1051 0510 5100` `4012 8888 8888 1881` `3782 822463 10005` |
| IBAN | `TN59 6223 4725 3989 6408 1287` `TN59 0439 7714 2378 7710 3977` `TN59 1294 2793 6619 1639 2904` `FR76 3373 8521 9949 4922 7234 703` `FR76 0578 4058 4738 4883 5226 849` |
| RIB | `17 388 7729409078496 73` `50696295227738960124` `17393861500907924560` `20522672777683890133` |

The cards are the test numbers that payment companies publish: they can't be charged.
- **Never paste a real message**, even with the names changed.

## What to write

Write what you would really send to ChatGPT or Claude, the way you really type it:

- "Reply to this message for me", with the message pasted under it.
- "Summarise this e-mail", "translate this", "correct my text", "write a mail to…".
- A question about an appointment, an order, a bill, a file at an administration.

Use your own languages and mix them as you do: French, English, Arabic, Tunisian Darija in Arabic letters or
in Latin letters with digits (`3andi`, `m3a`, `9oli`). Typos, no capitals, abbreviations: all welcome. That
is what real messages look like.

A few things are worth including, because they are hard:

- names that are also ordinary words (`Amal`, `Nour`, `Mabrouk`, `Rose`, `Pierre`);
- names in lowercase, nicknames, a first name alone after the full name;
- numbers that are **not** personal data: an order number, a price, a date, a reference;
- a long message with the personal data at the very end, as in a signature;
- two people with the same first name;
- a few conversations with nothing personal at all.

Please **don't try Nona on your text first**. We want text written without knowing what it catches.

## How to mark personal data

Copy [`TEMPLATE.txt`](TEMPLATE.txt) and replace its content. A conversation looks like this:

```
lang: aeb-Latn, fr
me: 3andi rendez-vous m3a [Sami Trabelsi](PERSON 1) ghodwa, a3tih [22 123 456](PHONE)
bot: Behi, sajjalt rendez-vous m3a [Sami](PERSON 1).
---
```

- **`lang:`** the languages of the conversation: `fr`, `en`, `ar` (standard Arabic), `aeb-Arab` (Darija in
  Arabic letters), `aeb-Latn` (Darija in Latin letters). Several if you mix: `lang: aeb-Latn, fr`.
- **`me:`** what you write. **`bot:`** what the assistant answers, if you want to write a second message
  after it. One message can take several lines.
- **`---`** (three dashes) on its own line ends a conversation.
- **`[text](TYPE)`** marks a piece of personal data: square brackets around it, its type in round brackets
  right after, nothing in between, all on one line.

Square brackets are only for marks. If your text has others (`[1]`, `[urgent]`), write them as `(1)`,
`(urgent)`. If a line you paste starts with `me:` or `bot:`, or is a line of dashes, put a `\` in front of it
(`\me: are you there?`) and it stays as text.

| Type | What to mark | Leave outside the brackets |
|---|---|---|
| `PERSON` | a full name, a first name alone, a surname alone, a nickname | `M.`, `Mme`, `Dr`, `si`, `khalti`, `3amm`; in Arabic the glued letter: `ل[سامي](PERSON)` |
| `PHONE` | the whole number, with `+216` and its spaces or dots | `tel:`, `nomrou` |
| `EMAIL` | the whole address | |
| `IBAN`, `RIB`, `CARD` | the whole number, with its spaces | the word `IBAN`, `RIB`, `carte` |
| `NATIONAL_ID` | an identity card number (CIN), when the sentence says it is one | |
| `IP_ADDRESS` | an IP address | |
| `LOCATION` | a city, a neighbourhood, a street, an address | countries and regions |
| `ORGANIZATION` | a named company, clinic or school | `la banque`, `l'hôpital` |

Two more marks:

- **The same person written two ways**: give both the same number, `[Sami Trabelsi](PERSON 1)` then
  `[Sami](PERSON 1)`. Two different people called Sami: `(PERSON 1)` and `(PERSON 2)`. Once someone has a
  number, write it every time. The numbers start again in each conversation.
- **Looks personal but isn't**: `[24176705](NOT)` for an order number, `[amal](NOT)` when it means hope.

A name used as an ordinary word, a country, a price: you can also leave them unmarked. `(NOT)` is for the ones
you think a program could get wrong.

When you are done, send the file to the person who asked you. Thank you.

---

## For the maintainer

A writer's file becomes part of the `outside` split, which is **never used to tune Nona**: read it to check
that nothing in it is real, not to fix what Nona misses in it.

1. Check the file and read what it holds. Give each writer a short code (`w1`, `w2`…); it goes into the
   conversation ids, the writer's name goes nowhere. The tool refuses what could be a typo in a mark rather
   than guess, and prints a `note:` for a phone that is no valid Tunisian, French or international number:
   ask for a realistic one if it is random digits (a Tunisian mobile starts with 2, 4, 5 or 9), keep it if it
   is how another country's numbers are written. Don't change a number to one Nona finds.

   ```
   uv run python -m nona.bench.outside check their-file.txt --writer w1
   ```

2. Convert it, then read every conversation with its labels. Look for anything that could be real (a
   plausible full name with a matching number, a real company's address) and for marks that break
   [the labelling guidelines](../../../docs/design/05-dataset.md#4-labelling-guidelines). Ask the writer to
   change what is doubtful; fix a misplaced bracket yourself. The format has no mark for a mention that
   even a reader can't attribute (two Samis, then a bare `Sami`): add `"ambiguous": true` to it in the JSONL.

   ```
   uv run python -m nona.bench.outside convert their-file.txt --writer w1 --out /tmp/w1.jsonl
   uv run python -m nona.bench.review /tmp/w1.jsonl
   ```

3. Add the conversations to `bench/data/outside.jsonl` (one file for all writers), check it with the other
   splits, and commit it with the writer's code in the message. Keep the writer's text file out of the
   repository.

   ```
   cat /tmp/w1.jsonl >> bench/data/outside.jsonl
   uv run python -m nona.bench.dataset check bench/data/dev.jsonl bench/data/test.jsonl bench/data/outside.jsonl
   ```

4. Measure, once the split is complete: `uv run nona bench --split outside --systems nona-ner`. Publish the
   number as it comes, next to the `test` one, and add the split to the
   [datasheet](../DATASHEET.md): how many writers, how they were found, what they were told (this page).
