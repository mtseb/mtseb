# Principles

These principles rank above every other rule.

**Who reads the code?** A developer who has just learned the language and its syntax. They must
be able to read any feature and its code without help.

1. **Least code, clearest code, least complexity.** The order of priority is: correct, then
   readable, then simple, then fast. Code passes its tests, shows its intent, has no duplication
   and has the fewest parts (Kent Beck's rules of simple design).
2. **Basic language features only.** No clever tricks, no dense one-liners, no hidden behaviour.
3. **Climb the complexity ladder one step at a time.** Start at the lowest step. Go one step
   higher only after several attempts with the simplest approach failed the tests, and say why in
   the section comment. The steps are in [python.md](python.md). The highest step (metaprogramming and hidden behaviour) needs the owner's
   approval.
4. **Tests have no simplicity limit.** They may be as complex as needed and as strict as
   possible: edge cases, broken input, error paths, property-based tests and invariants.
5. **Same quality everywhere.** Any random 10 % of the code must have the same quality as the
   rest. There is no quick or temporary code.
6. **Think before and after.** Before writing, find the simplest design. After writing, review it:
   could it be shorter, simpler or clearer? If yes, rewrite it.
7. **Use the common way.** Before implementing something, look at how the reference libraries do
   it and what the best practice is, then do the same. Do not invent a new way. The references are
   mteb for the benchmark design, then pandas, torch and numpy for code.
8. **Simple API, complexity inside.** Users work in one line, as with mteb, numpy and pandas
   (for example `mtseb.evaluate(model, tasks)`). The
   hard parts are solved inside the package, and the code inside follows the same readability
   rules ("pull complexity downwards", John Ousterhout).
9. **No shallow functions.** Do not split code only to make it shorter. Ten three-line functions
   that call each other are worse than one clear thirty-line function. Every function does real
   work.
10. **No speculative features.** Build only what is needed now. No option "for later".
11. **Explicit over implicit.** No hidden behaviour. If an implementation is hard to explain, it is
    a bad idea.
12. **Reproducible.** Every score comes from a fixed configuration and a fixed seed, and can be
    rebuilt from the repository and the named data. No look-ahead: nothing from a test period
    is used to build or tune anything.

## Sources

- John Ousterhout, *A Philosophy of Software Design*
- Kent Beck's rules of simple design: https://martinfowler.com/bliki/BeckDesignRules.html
- Raymond Hettinger, *Beyond PEP 8*: https://alexwlchan.net/2015/beyond-pep8
- PEP 20, *The Zen of Python*: https://peps.python.org/pep-0020/
