use std::{env, fs, io::Read, path::Path, time::Instant};
use webtrainer_pretraining::{Config, Data, Objective, Res, State, fixture};
fn read_bounded(path: &Path, max: usize) -> Res<Vec<u8>> {
    let file = fs::File::open(path).map_err(|e| e.to_string())?;
    let mut bytes = Vec::new();
    file.take(max as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() > max {
        return Err("input file exceeds bound".into());
    }
    Ok(bytes)
}
fn args() -> Res<()> {
    let a = env::args().collect::<Vec<_>>();
    match a.get(1).map(String::as_str){
 Some("fixture") if a.len()==3=>fs::write(&a[2],fixture()).map_err(|e|e.to_string()),
 Some("train"|"train-lejepa"|"resume") if a.len()==5=>{
  let d=Data::parse(&read_bounded(Path::new(&a[2]),16*1024*1024)?)?;
  let steps=a[4].parse::<u64>().map_err(|_|"invalid steps".to_owned())?;if steps==0||steps>1_000_000{return Err("invalid steps".into())}
  let path=Path::new(&a[3]);let mut s=if a[1]=="resume"{State::from_bytes(&read_bounded(path,136+2*256*256*8)?,&d)?}else{if path.exists(){return Err("checkpoint exists; use resume or a new output".into())}State::init_with_objective(&d,Config::new(16,8,16,20261228,0.04,0.5)?,if a[1]=="train-lejepa"{Objective::LeJepa}else{Objective::SimClr})?};
  let start=s.step;let t=Instant::now();let mut first=0.;let mut last=0.;for i in 0..steps{last=s.train_step(&d)?;if i==0{first=last}}let elapsed=t.elapsed();s.save(path)?;let (hit,n)=s.probe(&d)?;
  println!("step_start={start} step={} steps={steps} first_loss={first:.10} last_loss={last:.10} train_ms={:.3} eval_probe={hit}/{n} checkpoint_bytes={}",s.step,elapsed.as_secs_f64()*1000.,s.bytes().len());Ok(())},
 Some("probe") if a.len()==4=>{let d=Data::parse(&read_bounded(Path::new(&a[2]),16*1024*1024)?)?;let s=State::from_bytes(&read_bounded(Path::new(&a[3]),136+2*256*256*8)?,&d)?;let (h,n)=s.probe(&d)?;println!("step={} held_probe={h}/{n}",s.step);Ok(())},
 _=>Err("usage: webtrainer-pretraining fixture DATA | train DATA CHECKPOINT STEPS | train-lejepa DATA CHECKPOINT STEPS | resume DATA CHECKPOINT STEPS | probe DATA CHECKPOINT".into())}
}
fn main() {
    if let Err(e) = args() {
        eprintln!("pretraining: {e}");
        std::process::exit(2)
    }
}
