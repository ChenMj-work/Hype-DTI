"""Asserted isolated instrumentation; historical Full control flow is preserved."""
import ast


def patch_source(source):
    edits = []

    def replace(old, new, count=1):
        nonlocal source
        found = source.count(old)
        if found != count:
            raise RuntimeError("Patch mismatch {}/{}: {!r}".format(found, count, old))
        source = source.replace(old, new)
        edits.append(dict(old=old, new=new, count=count))

    replace('args.model_path = f"var_models/{args.dataset}"', 'args.model_path = args.historical_models')
    replace('args.pkl_path = f"var_pkls/{args.dataset}"', 'args.pkl_path = args.historical_pkls')
    replace('f"{model_path}/../{load_kge_model}"', 'resolve_model(args, load_kge_model, kge=True)')
    replace('model = GateModel(rel_model, self_model, args.double_layer).to(args.device)',
            'model = make_gate(rel_model, self_model, args).to(args.device)')
    replace('        rollback_state = None', '        stage_started(model, train_dataset, args, fun)\n        rollback_state = None')
    replace('            print(f"valid acc:{acc:.4f}, auc:{auc:.4f}, aupr:{aupr:.4f}")',
            '            print(f"valid acc:{acc:.4f}, auc:{auc:.4f}, aupr:{aupr:.4f}")\n'
            '            epoch_record(model, args, fun, i, loss, (acc, auc, aupr), train_dataloader)')
    replace('                best_gate_valid_acc = acc\n',
            '                best_gate_valid_acc = acc\n                capture_gate_valid_event(model, args, i, (acc, auc, aupr))\n')
    replace('                print(f"test acc:{test_acc:.4f}, auc:{test_auc:.4f}, aupr:{test_aupr:.4f}#")',
            '                print(f"test acc:{test_acc:.4f}, auc:{test_auc:.4f}, aupr:{test_aupr:.4f}#")\n'
            '                capture_test_event(model, args, fun, i, (acc, auc, aupr), (test_acc, test_auc, test_aupr))')
    # Record the original local variables exactly. These statements do not
    # select another state, refresh expert caches, or change authorization.
    replace('            accept_weight_text = ""',
            '            model.historical_deployment = {"predictor": best_expert_name if use_fallback else "gate",\n'
            '                "rule": fallback_rule, "reference_expert": best_expert_name, "use_fallback": use_fallback,\n'
            '                "cached_expert_valid": gate_expert_valid, "best_gate_valid": {"acc": best_gate_valid_acc, "auc": best_gate_valid_auc, "aupr": best_gate_valid_aupr},\n'
            '                "raw_gate_opt_test_aupr": raw_gate_opt_test_aupr}\n'
            '            accept_weight_text = ""')
    replace('        return model, test_acc, test_auc, test_aupr',
            '        stage_finished(model, args, fun, (test_acc, test_auc, test_aupr), opt_test_aupr)\n'
            '        if "projector" in fun or args.historical_variant == "b2":\n'
            '            export_final(model, valid_dataloader, test_dataloader, valid_eval_triples, test_eval_triples, args, fun,\n'
            '                         (test_acc, test_auc, test_aupr), opt_test_aupr)\n'
            '        return model, test_acc, test_auc, test_aupr')
    replace('    if args.load_kge_model:\n        print("**************************load kge model******************************")',
            '    if args.historical_variant == "b2":\n'
            '        train_module("train_self_pure", args, max_ephs=args.self_train_ephs)\n'
            '        return\n\n'
            '    if args.load_kge_model:\n        print("**************************load kge model******************************")')
    replace('_, _, _, _ = train_module("train_projector", args, triple_preds=triple_preds, rel_model=rel_model, self_model=self_model, max_ephs=args.gate_train_ephs)',
            'run_gate_stage(train_module, args, triple_preds, rel_model, self_model)')
    # Experts change in B1/joint S4. Select and score the same complete state
    # before authorizing deployment; the historical frozen Full path is untouched.
    replace('        gate_fallback_enabled = args.gate_accept_delta is not None or args.gate_fallback_margin >= 0',
            '        if "projector" in fun and (args.historical_variant == "b1" or args.historical_joint or getattr(args, "historical_paired_joint", False)):\n'
            '            from gatefix_runtime import prepare_selected_gate_state\n'
            '            gate_expert_valid, selected_valid, selected_test = prepare_selected_gate_state(\n'
            '                model, valid_dataloader, test_dataloader, args)\n'
            '            best_gate_valid_acc, best_gate_valid_auc, best_gate_valid_aupr = selected_valid\n'
            '            test_acc, test_auc, test_aupr = selected_test\n'
            '            opt_test_aupr = test_aupr\n'
            '        gate_fallback_enabled = args.gate_accept_delta is not None or args.gate_fallback_margin >= 0')
    replace('    if args.historical_variant == "b2":',
            '    if getattr(args, "gatefix_replay_s4", None):\n'
            '        from replay_s4 import replay_saved_s4\n'
            '        replay_saved_s4(train_module, args, esm_model)\n'
            '        return\n\n'
            '    if args.historical_variant == "b2":')
    ast.parse(source, feature_version=(3, 8))
    return source, edits
