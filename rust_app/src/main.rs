use eframe::egui;
use std::{io::{BufRead,BufReader},process::{Command,Stdio},sync::mpsc};
use serde_json::Value;

#[derive(Default)]
struct App { file:String, data:Vec<Value>, rx:Option<mpsc::Receiver<String>>,status:String }
fn chart(ui:&mut egui::Ui,v:&Value) {
    if let Some(xs)=v.as_array(){
        let (r,_)=ui.allocate_exact_size(egui::vec2(ui.available_width(),100.),egui::Sense::hover());
        let scale=xs.iter().filter_map(Value::as_f64).map(f64::abs).fold(1.0,f64::max);
        let points:Vec<_>=xs.iter().enumerate().map(|(i,x)|egui::pos2(r.left()+r.width()*i as f32/xs.len() as f32,r.center().y-48.*(x.as_f64().unwrap_or_default()/scale) as f32)).collect();
        if points.len()>1 {ui.painter().add(egui::Shape::line(points,egui::Stroke::new(1.5,egui::Color32::LIGHT_BLUE)));}
    }
}
impl eframe::App for App {
 fn update(&mut self,ctx:&egui::Context,_:&mut eframe::Frame){
    if let Some(rx)=&self.rx {
        match rx.try_recv(){
            Ok(s)=>match serde_json::from_str::<Value>(&s){Ok(v)=>self.data.push(v),Err(_)=>self.status=s},
            Err(mpsc::TryRecvError::Disconnected)=>self.rx=None,
            _=>()
        }
        ctx.request_repaint_after(std::time::Duration::from_millis(120));
    }
    egui::CentralPanel::default().show(ctx,|ui|{
        ui.heading("XLS-R  C / 15");
        ui.label("Audio path");
        ui.text_edit_singleline(&mut self.file);
        if ui.add_enabled(self.rx.is_none(),egui::Button::new("Analyze")).clicked(){
            self.data.clear();
            self.status="Loading".into();
            let (tx,rx)=mpsc::channel();
            self.rx=Some(rx);
            let path=self.file.clone();
            std::thread::spawn(move||{
                let result=(||->std::io::Result<bool>{
                    let mut child=Command::new("python").args(["-m","audio_deepfake_detector.src.desktop_c","models/C",&path]).stdout(Stdio::piped()).spawn()?;
                    for line in BufReader::new(child.stdout.take().unwrap()).lines(){let _=tx.send(line?);}
                    Ok(child.wait()?.success())
                })();
                let _=tx.send(if matches!(result,Ok(true)){"Done"}else{"Check terminal and model files"}.into());
            });
        }
        ui.label(&self.status);
        for v in &self.data{
            if v.get("rate").is_some(){ui.label(format!("{} Hz / {} s",v["rate"],v["seconds"]));}
            if v.get("wave").is_some(){ui.label("Waveform");chart(ui,&v["wave"]);ui.label("FFT (first frame)");chart(ui,&v["spectrum"]);}
            if v.get("label").is_some(){ui.heading(format!("{}   FAKE score {}",v["label"],v["score"]));ui.label("4 s segments");chart(ui,&v["segments"]);egui::ScrollArea::vertical().show(ui,|ui|{ui.label(v["segments"].to_string());});}
        }
    });
 }
}
fn main()->eframe::Result {eframe::run_native("Voice Check",Default::default(),Box::new(|_|Ok(Box::<App>::default())))}
