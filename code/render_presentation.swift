// macOS headless rendering of the shared presentation layout and Chinese guide.
import Foundation
import AppKit
import PDFKit

let root=CommandLine.arguments[1]
let dest=root+"/result/presentation"
let obj=try JSONSerialization.jsonObject(with:Data(contentsOf:URL(fileURLWithPath:dest+"/presentation-data.json"))) as! [String:Any]
let slides=obj["slides"] as! [[String:Any]]
var warnings:[String]=[]
func color(_ hex:String)->NSColor {
 let v=UInt32(hex,radix:16)!
 return NSColor(srgbRed:CGFloat((v>>16)&255)/255,green:CGFloat((v>>8)&255)/255,blue:CGFloat(v&255)/255,alpha:1)
}
func num(_ d:[String:Any],_ k:String)->CGFloat {CGFloat((d[k] as! NSNumber).doubleValue)}
func attrs(_ size:CGFloat,_ col:String,_ bold:Bool=false,_ align:String="left",_ chinese:Bool=false)->[NSAttributedString.Key:Any] {
 let p=NSMutableParagraphStyle();p.lineSpacing=size*0.10
 p.alignment=align=="right" ? .right : align=="center" ? .center : .left
 let name=chinese ? (bold ? "PingFangSC-Semibold":"PingFangSC-Regular"):(bold ? "Arial-BoldMT":"ArialMT")
 return [.font:NSFont(name:name,size:size) ?? NSFont.systemFont(ofSize:size,weight:bold ? .bold:.regular),.foregroundColor:color(col),.paragraphStyle:p]
}
func text(_ str:String,_ rect:CGRect,_ size:CGFloat,_ col:String,_ bold:Bool=false,_ align:String="left",_ chinese:Bool=false) {
 let a=attrs(size,col,bold,align,chinese)
 let measured=(str as NSString).boundingRect(with:NSSize(width:rect.width,height:10000),options:[.usesLineFragmentOrigin,.usesFontLeading],attributes:a)
 if measured.height>rect.height+2 {warnings.append("Text overflow \(String(str.prefix(65))) needs \(measured.height), has \(rect.height)")}
 (str as NSString).draw(with:rect,options:[.usesLineFragmentOrigin,.usesFontLeading],attributes:a)
}
func drawLine(_ x:CGFloat,_ y:CGFloat,_ w:CGFloat,_ h:CGFloat,_ col:String,_ width:CGFloat=1,_ dash:Bool=false) {
 let p=NSBezierPath();p.move(to:NSPoint(x:x,y:y));p.line(to:NSPoint(x:x+w,y:y+h));p.lineWidth=width
 if dash {p.setLineDash([5,3],count:2,phase:0)}
 color(col).setStroke();p.stroke()
}
func fmt(_ v:Double,_ format:String)->String {
 if format.contains("%") {return String(format:"%.0f%%",v*100)}
 let dec=format.components(separatedBy:".").dropFirst().first?.count ?? 0
 return (format.contains("$") ? "$":"")+String(format:"%.*f",dec,abs(v)<1e-10 ? 0:v)
}
func marker(_ name:String,_ x:CGFloat,_ y:CGFloat,_ c:String) {
 if name=="none" {return};let r:CGFloat=3.4;let p:NSBezierPath
 if name.lowercased().contains("square") {p=NSBezierPath(rect:NSRect(x:x-r,y:y-r,width:r*2,height:r*2))}
 else if name=="diamond" {p=NSBezierPath();p.move(to:NSPoint(x:x,y:y-r-1));p.line(to:NSPoint(x:x+r+1,y:y));p.line(to:NSPoint(x:x,y:y+r+1));p.line(to:NSPoint(x:x-r-1,y:y));p.close()}
 else {p=NSBezierPath(ovalIn:NSRect(x:x-r,y:y-r,width:r*2,height:r*2))}
 color(name.hasPrefix("hollow") ? "F7FAF7":c).setFill();p.fill();color(c).setStroke();p.lineWidth=1.3;p.stroke()
}
func drawChart(_ o:[String:Any]) {
 let x=num(o,"x"),y=num(o,"y"),w=num(o,"w"),h=num(o,"h")
 let px=x+59,py=y+12,pw=w-70,ph=h-62
 let xmin=num(o,"xmin"),xmax=num(o,"xmax"),ymin=num(o,"ymin"),ymax=num(o,"ymax")
 func X(_ v:CGFloat)->CGFloat {px+(v-xmin)/(xmax-xmin)*pw}
 func Y(_ v:CGFloat)->CGFloat {py+ph-(v-ymin)/(ymax-ymin)*ph}
 var yt=ceil(ymin/num(o,"ytick"))*num(o,"ytick")
 while yt<=ymax+0.00001 {
  drawLine(px,Y(yt),pw,0,"CFDDDA",0.7)
  text(fmt(Double(yt),o["yfmt"] as! String),CGRect(x:x+3,y:Y(yt)-7,w:48,h:18),11,"4D6874",false,"right")
  yt+=num(o,"ytick")
 }
 var xt=ceil(xmin/num(o,"xtick"))*num(o,"xtick")
 while xt<=xmax+0.00001 {
  text(fmt(Double(xt),o["xfmt"] as! String),CGRect(x:X(xt)-28,y:py+ph+7,w:56,h:18),11,"4D6874",false,"center")
  xt+=num(o,"xtick")
 }
 drawLine(px,py,0,ph,"4D6874",0.8);drawLine(px,py+ph,pw,0,"4D6874",0.8)
 text(o["xlabel"] as! String,CGRect(x:px-14,y:py+ph+31,w:pw+28,h:20),12,"16343F",false,"center")
 NSGraphicsContext.saveGraphicsState()
 let t=NSAffineTransform();t.translateX(by:x+1,yBy:py+ph);t.rotate(byDegrees:-90);t.concat()
 text(o["ylabel"] as! String,CGRect(x:0,y:0,w:ph,h:20),12,"16343F",false,"center")
 NSGraphicsContext.restoreGraphicsState()
 NSGraphicsContext.saveGraphicsState();NSBezierPath(rect:CGRect(x:px-4,y:py-4,width:pw+8,height:ph+8)).addClip()
 for s in o["series"] as! [[String:Any]] {
  let xs=(s["x"] as! [NSNumber]).map{CGFloat($0.doubleValue)},ys=(s["y"] as! [NSNumber]).map{CGFloat($0.doubleValue)}
  let c=s["color"] as! String
  if num(s,"width")>0 {
   let p=NSBezierPath();for i in 0..<xs.count {if i==0 {p.move(to:NSPoint(x:X(xs[i]),y:Y(ys[i])))} else {p.line(to:NSPoint(x:X(xs[i]),y:Y(ys[i])))}}
   p.lineWidth=num(s,"width");if s["dash"] as! Bool {p.setLineDash([5,3],count:2,phase:0)};color(c).setStroke();p.stroke()
  }
  for i in 0..<xs.count {marker(s["marker"] as! String,X(xs[i]),Y(ys[i]),c)}
 }
 NSGraphicsContext.restoreGraphicsState()
}
extension CGRect {init(x:CGFloat,y:CGFloat,w:CGFloat,h:CGFloat){self.init(x:x,y:y,width:w,height:h)}}
class SlideView:NSView {
 var slide:[String:Any]=[:]
 override var isFlipped:Bool {true}
 override func draw(_ dirtyRect:NSRect) {
  color(slide["bg"] as! String).setFill();bounds.fill()
  for o in slide["items"] as! [[String:Any]] {
   let type=o["type"] as! String
   if type=="text" {text(o["text"] as! String,CGRect(x:num(o,"x"),y:num(o,"y"),w:num(o,"w"),h:num(o,"h")),num(o,"size"),o["color"] as! String,o["bold"] as! Bool,o["align"] as! String)}
   else if type=="line" {drawLine(num(o,"x"),num(o,"y"),num(o,"w"),num(o,"h"),o["color"] as! String,num(o,"width"),o["dash"] as! Bool)}
   else if type=="chart" {drawChart(o)}
   else if type=="table" {
    let widths=(o["widths"] as! [NSNumber]).map{CGFloat($0.doubleValue)}
    for (ri,row) in (o["rows"] as! [[String]]).enumerated() {
     var cx=num(o,"x");let cy=num(o,"y")+CGFloat(ri)*num(o,"rowh")
     for (ci,cell) in row.enumerated() {
      color(ri==0 ? "16343F":ri%2==0 ? "EDF3F0":"FFFFFF").setFill();CGRect(x:cx,y:cy,w:widths[ci]-0.5,h:num(o,"rowh")-0.5).fill()
      text(cell,CGRect(x:cx+8,y:cy+10,w:widths[ci]-16,h:num(o,"rowh")-13),num(o,"size"),ri==0 ? "FFFFFF":"16343F",ri==0)
      cx+=widths[ci]
     }
    }
   }
  }
 }
}
let pdf=PDFDocument()
for (i,s) in slides.enumerated() {
 let v=SlideView(frame:NSRect(x:0,y:0,width:960,height:540));v.slide=s
 let d=v.dataWithPDF(inside:v.bounds);let page=PDFDocument(data:d)!.page(at:0)!
 pdf.insert(page,at:i)
}
pdf.write(to:URL(fileURLWithPath:dest+"/LLM-JIT-Presentation.pdf"))

// A short Chinese companion report, paginated by measured text height.
struct Block {var value:String;var size:CGFloat;var bold:Bool;var color:String;var space:CGFloat}
var blocks:[Block]=[]
func block(_ str:String,_ size:CGFloat=11,_ bold:Bool=false,_ col:String="16343F",_ space:CGFloat=10){blocks.append(Block(value:str,size:size,bold:bold,color:col,space:space))}
block("LLM-JIT 演示讲解稿",24,true)
block("正文 13 页，建议约 15 分钟。第 14–17 页用于答辩补充。",12,false,"4D6874")
block("核心结论",15,true)
block("在 GPU $0.50/小时、服务占用率 100%、Teacher 输入无缓存、每个 Student 就绪后处理 5,000 条未来请求的假设下，BGE + LR n9000、阈值 0.68 的观察准确率与 Teacher 同为 78.58%，预计计算费用节省 79.65%。这来自 1,013 条验证样本的回顾性分析，尚未证明上线非劣效。")
for (i,s) in slides.enumerated() {
 let title=(s["title"] as! String).isEmpty ? "Just-in-time distillation for text classification":s["title"] as! String
 block(String(format:"%02d  ",i+1)+title,13,true)
 block((s["notes"] as! String).components(separatedBy:"\n\nSources:")[0])
}
block("答辩时需要区分的四个概念",15,true)
block("Accuracy 对 CFPB 参考标签，Agreement 对 Teacher。纯 Student 与带 Teacher 回退的混合系统是不同评价对象。训练和推理有实测记录，未来 5,000 条成本与错误数量由验证分布外推。回本曲线只考虑计算费用，净收益另计双方错误损失。")
block("关键数字",15,true)
block("全部 Teacher：Accuracy 78.58%，F1 0.6833，费用 $0.7704。\nBGE n9000，阈值 0.60：Accuracy 77.49%，F1 0.6638，费用 $0.1111，节省 85.58%。\nBGE n9000，阈值 0.68：Accuracy 78.58%，F1 0.6856，费用 $0.1567，节省 79.65%。\nGemma3 n2000，阈值 0.73：Accuracy 77.99%，F1 0.6642，费用 $0.4830，节省 37.30%。")
block("完整证据：result/project-report.md 与 result/phase-2-cost-analysis/report.md。价格采用 2026 年 11 月 27 日快照。参考演示仅用于视觉风格，未沿用其中的数据、模型或实验协议。",10,false,"4D6874")
var pages:[[(Block,CGFloat,CGFloat)]]=[[]];var y:CGFloat=47
for (i,b) in blocks.enumerated() {
 let a=attrs(b.size,b.color,b.bold,"left",true)
 let h=ceil((b.value as NSString).boundingRect(with:NSSize(width:499,height:10000),options:[.usesLineFragmentOrigin,.usesFontLeading],attributes:a).height)+4
 var nextH:CGFloat=0
 if b.bold && i+1<blocks.count {
  let next=blocks[i+1]
  nextH=ceil((next.value as NSString).boundingRect(with:NSSize(width:499,height:10000),options:[.usesLineFragmentOrigin,.usesFontLeading],attributes:attrs(next.size,next.color,next.bold,"left",true)).height)+next.space+4
 }
 if y+h+nextH>789 {pages.append([]);y=47}
 pages[pages.count-1].append((b,y,h));y+=h+b.space
}
class GuideView:NSView {
 var blocks:[(Block,CGFloat,CGFloat)]=[];var page=1
 override var isFlipped:Bool {true}
 override func draw(_ r:NSRect) {
  NSColor.white.setFill();bounds.fill()
  for (b,y,h) in blocks {text(b.value,CGRect(x:48,y:y,w:499,h:h),b.size,b.color,b.bold,"left",true)}
  drawLine(48,810,499,0,"CFDDDA")
  text("LLM-JIT  /  中文讲解稿",CGRect(x:48,y:818,w:300,h:14),9,"4D6874",false,"left",true)
  text(String(page),CGRect(x:510,y:818,w:37,h:14),9,"4D6874",false,"right")
 }
}
let guide=PDFDocument()
for (i,b) in pages.enumerated() {let v=GuideView(frame:NSRect(x:0,y:0,width:595,height:842));v.blocks=b;v.page=i+1;guide.insert(PDFDocument(data:v.dataWithPDF(inside:v.bounds))!.page(at:0)!,at:i)}
guide.write(to:URL(fileURLWithPath:dest+"/presentation-guide.pdf"))
try JSONSerialization.data(withJSONObject:warnings,options:[.prettyPrinted]).write(to:URL(fileURLWithPath:"/private/tmp/llm-jit-pre/render-warnings.json"))
print("Rendered \(slides.count) slides and \(pages.count) guide pages. Warnings: \(warnings.count)")
