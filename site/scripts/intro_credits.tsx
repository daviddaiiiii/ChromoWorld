import React from 'react';
import {AbsoluteFill, Composition, Easing, interpolate, registerRoot, useCurrentFrame, useVideoConfig} from 'remotion';

const palette = ['#ff555c', '#ffcc00', '#33ff33', '#00d2d6', '#9955ff'];

function Credits() {
  const frame = useCurrentFrame();
  const {fps, durationInFrames} = useVideoConfig();
  const opacity = interpolate(frame, [0, 0.9*fps, durationInFrames-0.65*fps, durationInFrames-1],
    [0, 1, 1, 0], {extrapolateLeft:'clamp', extrapolateRight:'clamp', easing:Easing.inOut(Easing.cubic)});
  const reveal = interpolate(frame, [0.25*fps, 1.25*fps], [0, 1], {
    extrapolateLeft:'clamp', extrapolateRight:'clamp', easing:Easing.out(Easing.cubic),
  });

  return <AbsoluteFill style={{
    background:'radial-gradient(62% 72% at 50% 42%, #111b33 0%, #07090f 70%)',
    color:'#f2f6ff',
    fontFamily:'"Plus Jakarta Sans", "Avenir Next", -apple-system, sans-serif',
  }}>
    <div style={{position:'absolute',left:0,right:0,top:220,textAlign:'center',opacity}}>
      <div style={{display:'flex',justifyContent:'center',gap:8,marginBottom:26,scale:reveal+' 1'}}>
        {palette.map(color=><div key={color} style={{width:24,height:4,background:color,borderRadius:99}}/>)}
      </div>
      <div style={{fontSize:76,fontWeight:700,letterSpacing:-2.5}}>ChromoWorld</div>
      <div style={{marginTop:14,color:'#a6b2c7',fontSize:27,fontWeight:500}}>Chromosome identity in motion</div>
    </div>
    <div style={{position:'absolute',left:0,right:0,top:592,textAlign:'center',fontSize:19,color:'#8b98b2',opacity}}>
      “A Kind Of Hope” by Scott Buckley · CC BY 4.0 · scottbuckley.com.au
    </div>
  </AbsoluteFill>;
}

registerRoot(()=><Composition id="ChromoWorldCredits" component={Credits}
  durationInFrames={120} fps={24} width={1280} height={720}/>);
