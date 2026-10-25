# Data report (Phase 0.4)

```json
{
 "train": {
  "rows": 299967,
  "parse_fail": 0,
  "docstring_stripped": 52,
  "has_comment": 91421,
  "adv_ok": 281255,
  "adv_consistent_rename": 220838,
  "target_label": 0,
  "adv_fail:SyntaxError": 3677,
  "adv_fail:diff_insert": 7400,
  "adv_fail:diff_delete": 1231,
  "adv_fail:unaligned": 1193,
  "adv_fail:partial_cover": 359,
  "adv_fail:ambiguous_split": 2579,
  "adv_fail:no_change": 861,
  "adv_fail:not_names": 1412
 },
 "valid": {
  "rows": 10000,
  "parse_fail": 0,
  "docstring_stripped": 2,
  "has_comment": 3112,
  "adv_ok": 9344,
  "adv_consistent_rename": 7154,
  "target_label": 0,
  "adv_fail:diff_delete": 55,
  "adv_fail:not_names": 69,
  "adv_fail:SyntaxError": 123,
  "adv_fail:diff_insert": 234,
  "adv_fail:ambiguous_split": 101,
  "adv_fail:unaligned": 46,
  "adv_fail:partial_cover": 6,
  "adv_fail:no_change": 22
 },
 "test": {
  "rows": 14997,
  "parse_fail": 0,
  "docstring_stripped": 0,
  "has_comment": 4697,
  "adv_ok": 14122,
  "adv_consistent_rename": 10971,
  "target_label": 0,
  "adv_fail:diff_insert": 324,
  "adv_fail:SyntaxError": 170,
  "adv_fail:ambiguous_split": 132,
  "adv_fail:unaligned": 44,
  "adv_fail:diff_delete": 55,
  "adv_fail:no_change": 52,
  "adv_fail:not_names": 81,
  "adv_fail:partial_cover": 17
 }
}
```
