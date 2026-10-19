# Risks and Mitigation

| Risk | Mitigation |
|---|---|
| Synthetic data limits what we can claim | State dataset settings in the report; acknowledge in the Limitation Analysis; make no claims about real-market performance |
| Runtime and memory in Colab | Use `float32` arrays, chunked computation and a fixed test-user sample for evaluation |
| Module hand-offs slip | Agree array names and shapes in Phase 1; test each module on toy arrays before integration |
| Report exceeds 1,000 words | Each section has a word budget (see `report/`); team checks the total together before submission |
