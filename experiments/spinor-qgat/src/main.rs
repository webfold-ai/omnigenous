use spinor_qgat_experiment::{
    data::{self, Graph, Result, Split},
    model::{Kind, Model},
    train::{self, Config, State},
};
use std::{fs, path::Path, process::Command, time::Instant};
fn kind(s: &str) -> Result<Kind> {
    match s {
        "qgat" => Ok(Kind::Qgat),
        "gatv2" => Ok(Kind::Gatv2),
        _ => Err("kind must be qgat or gatv2".into()),
    }
}
fn json(path: &Path, value: &serde_json::Value) -> Result<()> {
    fs::write(path, serde_json::to_vec_pretty(value)?)?;
    Ok(())
}
fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str){
        Some("fetch") if args.len()==2=>{
            let status=Command::new("curl").args(["--fail","--location","--max-time","120",data::PUBMED_URL,"--output",&args[1]]).status()?;
            if !status.success(){return Err("dataset retrieval failed (TLS remains verified)".into());}
            let bytes=fs::read(&args[1])?;let sha=data::sha256(&bytes);if sha!=data::PUBMED_SHA256{return Err(format!("dataset digest mismatch: {sha}").into());}
            println!("{}",serde_json::json!({"url":data::PUBMED_URL,"sha256":sha,"bytes":bytes.len()}));
        },
        Some("inspect") if args.len()==2=>{
            let start=Instant::now();let g=Graph::pubmed(Path::new(&args[1]))?;let split=g.split(120)?;
            println!("{}",serde_json::json!({"input_sha256":g.input_sha256,"nodes":g.labels.len(),"features":g.dims,"classes":g.classes,"edges_with_self_loops":g.edges(),"feature_nonzeros":g.features.iter().map(Vec::len).sum::<usize>(),"split_sha256":data::sha256(&serde_json::to_vec(&split)?),"native_ingestion_seconds":start.elapsed().as_secs_f64(),"peak_rss_kib":train::peak_rss_kib()}));
        },
        Some("bench") if args.len()==4=>{
            let g=Graph::pubmed(Path::new(&args[1]))?;let k=kind(&args[2])?;let n:usize=args[3].parse()?;let split=g.split(120)?;
            if n==0 || n>split.train.len(){return Err("bench count must be 1..60".into());}
            let m=Model::new(k,g.dims,g.classes,4,120)?;let start=Instant::now();let out=m.compute(&g,&split.train[..n],true)?;let seconds=start.elapsed().as_secs_f64();
            println!("{}",serde_json::json!({"kind":k,"input_sha256":g.input_sha256,"destinations":n,"edges":out.edges,"loss":out.loss,"gradient_l2":out.gradient.iter().map(|v|v*v).sum::<f64>().sqrt(),"forward_backward_seconds":seconds,"edges_per_second":out.edges as f64/seconds,"peak_process_rss_kib":train::peak_rss_kib(),"parameters":m.parameters.len(),"includes_full_graph_projection_cache":true}));
        },
        Some("train") if args.len()==5=>{
            let (graph,split,_)=Graph::pubmed_corrected(Path::new(&args[1]),Path::new(&args[2]))?;
            spinor_qgat_experiment::fit::run(&graph,&split,Path::new(&args[3]),Some(Path::new(&args[4])))?;
        },
        Some("resume") if args.len()==4=>{
            let (graph,split,_)=Graph::pubmed_corrected(Path::new(&args[1]),Path::new(&args[2]))?;
            spinor_qgat_experiment::fit::run(&graph,&split,Path::new(&args[3]),None)?;
        },
        Some("pilot-train") if args.len()==6=>{
            let g=Graph::pubmed(Path::new(&args[1]))?;let k=kind(&args[2])?;let dir=Path::new(&args[3]);fs::create_dir_all(dir)?;
            let cfg=Config{epochs:args[4].parse()?,seed:args[5].parse()?,..Config::default()};let split=g.split(cfg.split_seed)?;let mut state=State::new(&g,k,cfg,split)?;
            state.save(&dir.join("last.checkpoint.json"))?;
            while state.epoch<state.config.epochs{state.step(&g)?;state.save(&dir.join("last.checkpoint.json"))?;if state.epoch%10==0{eprintln!("{:?} epoch={} validation_loss={:.6} train_seconds={:.3}",k,state.epoch,state.history.last().unwrap().validation_loss,state.training_seconds);}}
            let report=train::report(&g,&state)?;json(&dir.join("receipt.json"),&report)?;json(&dir.join("split.json"),&serde_json::to_value(&state.split)?)?;
            json(&dir.join("history.json"),&serde_json::to_value(&state.history)?)?;
            let selected=state.selected();let cache=selected.prepare(&g)?;let circuit=if k==Kind::Qgat{Some(selected.circuit()?)}else{None};
            json(&dir.join("edge-evidence.json"),&serde_json::to_value(selected.segment(&g,&cache,state.split.test[0],circuit.as_ref())?)?)?;
            println!("{}",serde_json::to_string(&report)?);
        },
        Some("pilot-resume") if args.len()==4=>{
            let g=Graph::pubmed(Path::new(&args[1]))?;let mut state=State::load(Path::new(&args[2]),&g)?;let dir=Path::new(&args[3]);fs::create_dir_all(dir)?;
            while state.epoch<state.config.epochs{state.step(&g)?;state.save(&dir.join("last.checkpoint.json"))?;}
            let report=train::report(&g,&state)?;json(&dir.join("receipt.json"),&report)?;println!("{}",report);
        },
        Some("toy") if args.len()==2=>{
            let dir=Path::new(&args[1]);fs::create_dir_all(dir)?;let g=Graph::toy();let split=Split{train:(0..16).collect(),validation:(16..20).collect(),test:(20..24).collect()};
            for k in [Kind::Qgat,Kind::Gatv2]{
                let cfg=Config{epochs:100,heads:4,..Config::default()};let mut state=State::new(&g,k,cfg,split.clone())?;
                while state.epoch<state.config.epochs{state.step(&g)?;}
                let report=train::report(&g,&state)?;let name=if k==Kind::Qgat{"qgat"}else{"gatv2"};
                json(&dir.join(format!("{name}-receipt.json")),&report)?;state.save(&dir.join(format!("{name}.checkpoint.json")))?;println!("{}",report);
            }
        },
        _=>return Err("usage: spinor-qgat-experiment train FILE TEST_INDEX OUT CONFIG.json | resume FILE TEST_INDEX OUT | pilot-train FILE qgat|gatv2 OUT EPOCHS SEED | pilot-resume FILE CHECKPOINT OUT | fetch FILE | inspect FILE | bench FILE qgat|gatv2 N | toy OUT".into()),
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
