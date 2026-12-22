# Benchmark's structure

```
DEFINE groups of models; GMS := [g0, g1, ..., gM]
DEFINE

FOR GM in GMS:
    
    PREPARE THE MODELS of GM

    RUN locust-benchmark
    Analize results, extract -> EnEff[model] = Energy / Tokens
    Construct lm_eval (**) tests-settings
    RUN accuracy-test; --log-samples=False; (***)
    
    # Store all outputs (They shouldn't be too big)

DATA ANALYSIS


(*) Note -> (**) and (***) all end up in tasks-settings . 

(**)  -> The usual ones, limit reasoning tokens to match energy.
       \_ For multiple values of reasoning budgets -> just create more "tasks" with diff reasoning_toks for each model.

(***) --> # I will take the less eficient, easier path to not modify the framework (see last two lines)
        | it might be better to split evaluation this way:
        | Control subset -> with --log_samples=True;
        | Test subset -> with --log_samples=False;
        | ## This is to be able to diagnose eventual problems afterwords, and if needed
        | ## to extract statistics about the effectiveness of the test.
        | !! implementation >> split them in the tests-settings file as different benchmarks..
        | !! to avoid complexity I will just run the full benchmark with log_samples=False
        | !! then run it again with --limit M; and log_samples=True.
```
