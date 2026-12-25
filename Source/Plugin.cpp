#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
#include "BinaryData.h"
using namespace juce;

static AudioProcessorValueTreeState::ParameterLayout layout()
{
    AudioProcessorValueTreeState::ParameterLayout l;
    auto knob = [&](const char* id, float def) {
        l.add(std::make_unique<AudioParameterFloat>(ParameterID{id,1}, id, NormalisableRange<float>(0.f,100.f), def)); };
    auto sw = [&](const char* id, bool def) {
        l.add(std::make_unique<AudioParameterBool>(ParameterID{id,1}, id, def)); };
    auto list = [&](const char* id, StringArray items) {
        l.add(std::make_unique<AudioParameterChoice>(ParameterID{id,1}, id, items, 0)); };
    knob("distortion",35); knob("comp",0); knob("tone",50); knob("output",50); knob("mix",100);
    NormalisableRange<float> hz(20.f,20000.f); hz.setSkewForCentre(632.f);
    l.add(std::make_unique<AudioParameterFloat>(ParameterID{"scfilter",1}, "SC Filter", hz, 100.f));
    list("type", {"Odd","Even"}); list("tube", {"Triode","Pentode"}); list("ovsmp", {"Off","2x","4x","8x"});
    sw("iron",false); sw("power",true); sw("gainlink",true); sw("meterout",false);
    return l;
}

struct Chiling : AudioProcessor, AsyncUpdater
{
    UndoManager undo;
    AudioProcessorValueTreeState state{*this, &undo, "CHILING", layout()};
    std::atomic<float> level[2]{}, gr{0};
    std::unique_ptr<dsp::Oversampling<float>> os[3];
    dsp::DryWetMixer<float> mixer{8192};
    float env=0, scLow[2]{}, toneLow[2]{}, ironLow[2]{}, dcX[2]{}, dcY[2]{};
    int maxBlock=512; std::atomic<int> latency{0};

    Chiling() : AudioProcessor(BusesProperties().withInput("In",AudioChannelSet::stereo()).withOutput("Out",AudioChannelSet::stereo())) {}
    float get(const char* id) const { return state.getRawParameterValue(id)->load(); }

    bool isBusesLayoutSupported(const BusesLayout& b) const override {
        auto o=b.getMainOutputChannelSet();
        return o==b.getMainInputChannelSet() && (o==AudioChannelSet::mono() || o==AudioChannelSet::stereo());
    }
    void prepareToPlay(double sr, int n) override {
        maxBlock=n; auto ch=(uint32)getTotalNumOutputChannels();
        for (int i=0;i<3;++i) {
            os[i]=std::make_unique<dsp::Oversampling<float>>(ch, (size_t)(i+1), dsp::Oversampling<float>::filterHalfBandPolyphaseIIR, true, true);
            os[i]->initProcessing((size_t)n);
        }
        mixer.prepare({sr,(uint32)n,ch});
        env=0; for (int c=0;c<2;++c) scLow[c]=toneLow[c]=ironLow[c]=dcX[c]=dcY[c]=0;
        int i=(int)get("ovsmp"); latency = i ? (int)os[i-1]->getLatencyInSamples() : 0;
        setLatencySamples(latency);
    }
    void releaseResources() override {}
    void handleAsyncUpdate() override { setLatencySamples(latency); }

    static float shape(float x, bool pentode) {
        return pentode ? x/std::cbrt(1.f+std::abs(x*x*x)) : std::tanh(x);
    }
    void processBlock(AudioBuffer<float>& buf, MidiBuffer&) override {
        ScopedNoDenormals nd;
        dsp::AudioBlock<float> all(buf);
        for (int s=0;s<buf.getNumSamples();s+=maxBlock)
            chunk(all.getSubBlock((size_t)s, (size_t)jmin(maxBlock, buf.getNumSamples()-s)));
    }
    void chunk(dsp::AudioBlock<float> block) {
        const int ch=(int)block.getNumChannels(), n=(int)block.getNumSamples();
        const float sr=(float)getSampleRate(), comp=get("comp")/100, d=get("distortion")/100;
        const bool pent=get("tube")>0.5f, even=get("type")>0.5f, meterOut=get("meterout")>0.5f;
        auto coef=[sr](float f){ return 1.f-std::exp(-MathConstants<float>::twoPi*jmin(f,sr*0.45f)/sr); };
        auto meter=[&]{ for (int c=0;c<2;++c) { auto* p=block.getChannelPointer((size_t)jmin(c,ch-1));
            float m=0; for (int i=0;i<n;++i) m=jmax(m,std::abs(p[i])); level[c]=jmax(level[c].load(),m); } };
        if (!meterOut) meter();

        const int q=(int)get("ovsmp");
        const int lat=q ? (int)os[q-1]->getLatencyInSamples() : 0;
        if (lat!=latency) { latency=lat; triggerAsyncUpdate(); }
        mixer.setWetLatency((float)lat);
        mixer.setWetMixProportion(get("power")>0.5f ? get("mix")/100 : 0.f);
        mixer.pushDrySamples(block);

        // Compresor estéreo enlazado, con paso alto en el detector
        const float sc=coef(get("scfilter")), att=coef(32.f), rel=coef(1.6f);
        const float thr=-36.f*comp, slope=0.75f*comp;
        float maxGr=0;
        for (int i=0;i<n;++i) {
            float det=0;
            for (int c=0;c<ch;++c) { float x=block.getSample(c,i); scLow[c]+=sc*(x-scLow[c]); det=jmax(det,std::abs(x-scLow[c])); }
            env+=(det>env?att:rel)*(det-env);
            float red=jmax(0.f, Decibels::gainToDecibels(env)-thr)*slope;
            maxGr=jmax(maxGr,red);
            float g=Decibels::decibelsToGain(-red + 9.f*comp);
            for (int c=0;c<ch;++c) block.setSample(c,i,block.getSample(c,i)*g);
        }
        gr=jmax(gr.load(),maxGr);

        // Válvula: la polarización (bias) genera armónicos pares
        const float drive=1.f+39.f*d*d, bias=even?0.5f:0.f, rest=shape(bias,pent);
        const float makeup=get("gainlink")>0.5f ? 0.25f/shape(0.25f*drive,pent) : 1.f;
        auto saturate=[&](dsp::AudioBlock<float> b){
            for (size_t c=0;c<b.getNumChannels();++c) { auto* p=b.getChannelPointer(c);
                for (size_t i=0;i<b.getNumSamples();++i) p[i]=(shape(p[i]*drive+bias,pent)-rest)*makeup; } };
        if (q) { auto up=os[q-1]->processSamplesUp(block); saturate(up); os[q-1]->processSamplesDown(block); }
        else saturate(block);

        const float t=(get("tone")-50)/50, lo=Decibels::decibelsToGain(-6*t), hi=Decibels::decibelsToGain(6*t);
        const float tc=coef(1000), ic=coef(120), out=Decibels::decibelsToGain((get("output")-50)*0.48f);
        const bool iron=get("iron")>0.5f;
        for (int c=0;c<ch;++c) { auto* p=block.getChannelPointer((size_t)c);
            for (int i=0;i<n;++i) {
                float y=p[i]-dcX[c]+0.999f*dcY[c]; dcX[c]=p[i]; dcY[c]=y;   // quita DC
                toneLow[c]+=tc*(y-toneLow[c]); y=toneLow[c]*lo+(y-toneLow[c])*hi;
                if (iron) { ironLow[c]+=ic*(y-ironLow[c]); y+=0.35f*std::tanh(2*ironLow[c]); }
                p[i]=y*out;
            } }
        mixer.mixWetSamples(block);
        if (meterOut) meter();
    }

    AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const String getName() const override { return "CHILING"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const String getProgramName(int) override { return {}; }
    void changeProgramName(int, const String&) override {}
    void getStateInformation(MemoryBlock& m) override { if (auto x=state.copyState().createXml()) copyXmlToBinary(*x,m); }
    void setStateInformation(const void* d, int s) override {
        if (auto x=getXmlFromBinary(d,s)) if (x->hasTagName("CHILING")) state.replaceState(ValueTree::fromXml(*x));
    }
};

struct Knob { const char* id; float x,y,r; };
static const Knob knobs[]={{"distortion",257,470,156},{"output",1115,470,156},{"comp",142,803,101},
                           {"tone",384,804,101},{"scfilter",1022,804,101},{"type",1240,804,101}};

struct Canvas : Component, Timer
{
    Chiling& p; Image bg=ImageCache::getFromMemory(BinaryData::fondo_png, BinaryData::fondo_pngSize);
    float shown[2]{}, red=0, dragStart=0; RangedAudioParameter* drag=nullptr;
    ValueTree ab[2]; int slot=0, preset=0;
    Canvas(Chiling& c):p(c) { setSize(1374,1145); startTimerHz(30); }
    RangedAudioParameter* par(const char* id) { return p.state.getParameter(id); }
    void set(const char* id, float real) { auto* a=par(id); a->beginChangeGesture(); a->setValueNotifyingHost(a->convertTo0to1(real)); a->endChangeGesture(); }

    void timerCallback() override {
        for (int c=0;c<2;++c) shown[c]=jmax(p.level[c].exchange(0), shown[c]*0.82f);
        red=jmax(p.gr.exchange(0), red*0.82f); repaint();
    }
    void text(Graphics& g, String s, Rectangle<int> r, float h, Colour c=Colour(0xffff4040)) {
        g.setColour(Colour(0xff160606)); g.fillRect(r); g.setColour(c);
        g.setFont(FontOptions(h, Font::bold)); g.drawText(s,r,Justification::centred);
    }
    void paint(Graphics& g) override {
        g.drawImage(bg, getLocalBounds().toFloat());
        const Colour gold(0xffffd27a);
        for (auto& k:knobs) {
            const bool isGold=String(k.id)=="comp";
            const float r=k.r, a=degreesToRadians(-148.f+296.f*par(k.id)->getValue());
            g.setColour(Colour(0xf5120505)); g.fillEllipse(k.x-r,k.y-r,2*r,2*r);
            g.setColour(gold);
            for (int i=0;i<=10;++i) { float t=degreesToRadians(-148.f+29.6f*i);
                g.drawLine(k.x+std::sin(t)*r*0.82f, k.y-std::cos(t)*r*0.82f, k.x+std::sin(t)*r*0.94f, k.y-std::cos(t)*r*0.94f, 3); }
            const Colour base=isGold?Colour(0xffd99a12):Colour(0xffc40f14);
            const float b=r*0.62f;
            g.setGradientFill(ColourGradient(base.brighter(0.5f),k.x-b,k.y-b,base.darker(2.f),k.x+b,k.y+b,true));
            g.fillEllipse(k.x-b,k.y-b,2*b,2*b);
            Path tip; tip.addQuadrilateral(-r*0.06f,-r*0.92f, r*0.06f,-r*0.92f, r*0.17f,r*0.55f, -r*0.17f,r*0.55f);
            tip.applyTransform(AffineTransform::rotation(a).translated(k.x,k.y));
            DropShadow(Colours::black,10,{4,6}).drawForPath(g,tip);
            g.setGradientFill(ColourGradient(base.brighter(0.4f),k.x-b,k.y,base.darker(0.8f),k.x+b,k.y,false));
            g.fillPath(tip);
            g.setColour(Colours::white); Path mark; mark.addRectangle(-2.f,-r*0.9f,4.f,r*0.35f);
            g.fillPath(mark, AffineTransform::rotation(a).translated(k.x,k.y));
        }
        auto toggle=[&](Rectangle<float> r, bool right) {
            g.setColour(Colours::black); g.fillRoundedRectangle(r,r.getHeight()/2);
            g.setColour(Colours::lightgrey); g.fillEllipse(right?r.getRight()-30:r.getX()+2, r.getY()+2, 28, 28);
        };
        const bool on=p.get("power")>0.5f;
        toggle({158,157,76,32}, !on); toggle({1150,157,72,32}, p.get("meterout")>0.5f);
        g.setColour(on?Colour(0xffff2a1a):Colour(0xff300808)); g.fillEllipse(178,117,28,28);

        const bool lit[]={p.get("tube")<0.5f, p.get("tube")>0.5f, p.get("iron")>0.5f};
        for (int i=0;i<3;++i) { Rectangle<float> r(551+102.f*i,912,72,72);
            g.setColour(lit[i]?Colour(0xffffc22e):Colour(0xff252020)); g.fillEllipse(r);
            g.setColour(lit[i]?Colours::white:Colours::grey); g.drawEllipse(r.reduced(8),3);
            g.setFont(FontOptions(28,Font::bold)); g.drawText("D"+String(i+1),r,Justification::centred); }

        auto dbX=[](float db){ return db>-12 ? 946+db*14.8f : db>-24 ? 768+(db+12)*14.2f : 598+(db+24)*7.f; };
        for (int c=0;c<2;++c) {
            g.setColour(Colour(0xff0c0303));
            g.fillRoundedRectangle(418,110.f+38*c,548,24,10); g.fillRoundedRectangle(418,1024.f+42*c,548,26,10);
            const float db=Decibels::gainToDecibels(shown[c]);
            for (float x=424;x<956;x+=21) {
                if (x < 943+db*14.1f) { g.setColour(Colour(0xffff2a20)); g.fillEllipse(x,116.f+38*c,13,13); }
                if (red>0.2f && x>dbX(-jmin(red,48.f))-10) { g.setColour(Colour(0xff35ff5a)); g.fillEllipse(x,1030.f+42*c,13,13); }
            }
        }
        const char* names[]={"Default","Voz cálida","Bajo hierro","Drum bus","Dragón"};
        text(g, String::fromUTF8(names[preset]), {346,40,102,30}, 21);
        text(g, String(roundToInt(p.get("mix")))+"%", {622,24,72,30}, 21);
        const float ma=degreesToRadians(-148+2.96f*p.get("mix"));
        g.setColour(Colour(0xff160606)); g.fillEllipse(576,21,34,34);
        g.setColour(Colours::white); g.drawLine(593,38,593+std::sin(ma)*16,38-std::cos(ma)*16,3);
        text(g, par("ovsmp")->getCurrentValueAsText(), {735,41,68,28}, 21);
        text(g, p.get("gainlink")>0.5f?"On":"Off", {855,41,70,28}, 21);
        text(g, "A", {1032,16,58,50}, 38, slot==0?Colour(0xffff4040):Colours::grey);
        text(g, "B", {1102,16,58,50}, 38, slot==1?Colour(0xffff4040):Colours::grey);
        g.setColour(gold); g.setFont(FontOptions(13,Font::bold));
        g.drawText("ANALOG HARMONIC ENHANCER",524,341,320,14,Justification::centred);
    }

    void loadPreset(int i) {
        preset=(i+5)%5; p.undo.beginNewTransaction();
        const float v[5][7]={ // distortion, comp, tone, output, tube, type, iron
            {35,0,50,50,0,0,0},{28,35,58,50,0,1,0},{45,40,40,48,0,1,1},{55,60,55,47,1,0,1},{85,25,62,42,1,1,1}};
        const char* ids[]={"distortion","comp","tone","output","tube","type","iron"};
        for (int k=0;k<7;++k) set(ids[k],v[preset][k]);
    }
    void mouseDown(const MouseEvent& e) override {
        const auto m=e.position.toInt(); drag=nullptr;
        auto in=[&](int x,int y,int w,int h){ return Rectangle<int>(x,y,w,h).contains(m); };
        auto flip=[&](const char* id){ set(id, p.get(id)>0.5f?0.f:1.f); };
        p.undo.beginNewTransaction();
        for (auto& k:knobs) if (m.toFloat().getDistanceFrom({k.x,k.y})<k.r) drag=par(k.id);
        if (in(498,4,208,68)) drag=par("mix");
        if (drag) { dragStart=drag->getValue(); drag->beginChangeGesture(); return; }
        if (in(120,110,170,82)) flip("power");
        else if (in(1110,150,170,46)) flip("meterout");
        else if (in(551,912,72,72)) set("tube",0);
        else if (in(653,912,72,72)) set("tube",1);
        else if (in(755,912,72,72)) flip("iron");
        else if (in(300,4,46,68)) loadPreset(preset-1);
        else if (in(450,4,46,68)) loadPreset(preset+1);
        else if (in(710,4,118,68)) set("ovsmp", float(((int)p.get("ovsmp")+1)%4));
        else if (in(830,4,122,68)) flip("gainlink");
        else if (in(1030,15,62,52) || in(1100,15,62,52)) {
            const int next=m.x<1096?0:1;
            if (next!=slot) { ab[slot]=p.state.copyState(); slot=next;
                if (ab[slot].isValid()) p.state.replaceState(ab[slot].createCopy()); p.undo.clearUndoHistory(); }
        }
        else if (in(1170,8,64,62)) p.undo.undo();
        else if (in(1238,8,64,62)) p.undo.redo();
        else if (in(1310,12,58,56)) {
            PopupMenu menu; menu.addItem(1,String::fromUTF8("Tamaño 60 %")); menu.addItem(2,String::fromUTF8("Tamaño 75 %")); menu.addItem(3,String::fromUTF8("Tamaño 100 %"));
            menu.showMenuAsync({}, [safe=Component::SafePointer<Component>(getParentComponent())](int r){
                const float s[]={0.6f,0.75f,1.f}; if (r>0 && safe) safe->setSize(roundToInt(1374*s[r-1]), roundToInt(1145*s[r-1])); });
        }
    }
    void mouseDrag(const MouseEvent& e) override {
        if (drag) drag->setValueNotifyingHost(jlimit(0.f,1.f, dragStart - e.getDistanceFromDragStartY()/(e.mods.isShiftDown()?1200.f:250.f)));
    }
    void mouseUp(const MouseEvent&) override { if (drag) drag->endChangeGesture(); drag=nullptr; }
    void mouseDoubleClick(const MouseEvent& e) override {
        for (auto& k:knobs) if (e.position.getDistanceFrom({k.x,k.y})<k.r) set(k.id, par(k.id)->convertFrom0to1(par(k.id)->getDefaultValue()));
    }
};

struct Editor : AudioProcessorEditor
{
    Canvas canvas;
    Editor(Chiling& p) : AudioProcessorEditor(p), canvas(p) {
        addAndMakeVisible(canvas); setResizable(true,true);
        setResizeLimits(687,573,1374,1145); getConstrainer()->setFixedAspectRatio(1374.0/1145.0);
        setSize(893,744);
    }
    void resized() override { canvas.setTransform(AffineTransform::scale(getWidth()/1374.f)); }
};
AudioProcessorEditor* Chiling::createEditor() { return new Editor(*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Chiling(); }
