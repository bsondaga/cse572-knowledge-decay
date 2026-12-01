Table 9e. Pythia-160m versus Pythia-410m (Task 25). The two runs are not directly comparable: they use different updates (160m checkpoint scenario, 410m controlled update) and different populations (n_facts differ, and the forgetting rates are 34% versus 13%). OLMo is deferred (Task 23).

| run | scenario | n_facts | forget_rate | rho_s_pop | p_s_pop | rho_o_pop | rho_degree | gap_q1_minus_q4 | kmeans_forget_spread |
|---|---|---|---|---|---|---|---|---|---|
| pythia160m | checkpoint step 50000 to 143000 (no controlled update) | 299 | 0.338 | 0.116 | 0.044 | 0.184 | 0.201 | -0.133 | 0.242 |
| pythia410m | controlled TinyStories update, lr 1e-5 | 557 | 0.129 | 0.059 | 0.161 | 0.045 | 0.042 | -0.044 | 0.134 |
