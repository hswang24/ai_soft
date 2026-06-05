from pathlib import Path

svg = r'''
<svg width="1200" height="700" viewBox="0 0 1200 700"
     xmlns="http://www.w3.org/2000/svg">

  <defs>
    <linearGradient id="frontGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#1f77b4"/>
      <stop offset="45%" stop-color="#22a6b3"/>
      <stop offset="70%" stop-color="#f9ca24"/>
      <stop offset="100%" stop-color="#eb4d4b"/>
    </linearGradient>

    <linearGradient id="layerGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#3da5d9"/>
      <stop offset="50%" stop-color="#2ecc71"/>
      <stop offset="100%" stop-color="#9b59b6"/>
    </linearGradient>

    <marker id="arrow" markerWidth="10" markerHeight="10"
            refX="8" refY="3" orient="auto" markerUnits="strokeWidth">
      <path d="M0,0 L8,3 L0,6 Z" fill="#111"/>
    </marker>

    <style>
      .label { font-family: "Times New Roman", serif; font-size: 42px; fill: #111; }
      .small { font-family: "Times New Roman", serif; font-size: 38px; fill: #111; }
      .formula { font-family: "Times New Roman", serif; font-size: 48px; fill: #111; }
      .line { stroke: #111; stroke-width: 3; fill: none; marker-end: url(#arrow); }
      .line2 { stroke: #111; stroke-width: 3; fill: none; marker-start: url(#arrow); marker-end: url(#arrow); }
      .coast { stroke: white; stroke-width: 2; fill: none; opacity: 0.9; }
      .flow { stroke: white; stroke-width: 1.2; fill: none; opacity: 0.45; }
    </style>
  </defs>

  <!-- tensor layers -->
  <g transform="translate(220,110)">
    <!-- back layers -->
    <g opacity="0.42">
      <rect x="240" y="-72" width="650" height="300" rx="8"
            fill="url(#layerGrad)" stroke="white" stroke-width="2"/>
      <rect x="220" y="-60" width="650" height="300" rx="8"
            fill="url(#layerGrad)" stroke="white" stroke-width="2"/>
      <rect x="200" y="-48" width="650" height="300" rx="8"
            fill="url(#layerGrad)" stroke="white" stroke-width="2"/>
      <rect x="180" y="-36" width="650" height="300" rx="8"
            fill="url(#layerGrad)" stroke="white" stroke-width="2"/>
      <rect x="160" y="-24" width="650" height="300" rx="8"
            fill="url(#layerGrad)" stroke="white" stroke-width="2"/>
      <rect x="140" y="-12" width="650" height="300" rx="8"
            fill="url(#layerGrad)" stroke="white" stroke-width="2"/>
      <rect x="120" y="0" width="650" height="300" rx="8"
            fill="url(#layerGrad)" stroke="white" stroke-width="2"/>
      <rect x="100" y="12" width="650" height="300" rx="8"
            fill="url(#layerGrad)" stroke="white" stroke-width="2"/>
      <rect x="80" y="24" width="650" height="300" rx="8"
            fill="url(#layerGrad)" stroke="white" stroke-width="2"/>
      <rect x="60" y="36" width="650" height="300" rx="8"
            fill="url(#layerGrad)" stroke="white" stroke-width="2"/>
    </g>

    <!-- front layer -->
    <rect x="0" y="70" width="650" height="300" rx="8"
          fill="url(#frontGrad)" stroke="white" stroke-width="3"/>

    <!-- simplified world-map / weather-like lines -->
    <path class="coast" d="M60,155 C100,120 150,125 190,145 C240,170 275,135 320,155
                           C370,180 430,130 490,150 C540,165 585,145 620,165"/>
    <path class="coast" d="M90,240 C130,215 180,225 230,245 C290,270 350,230 410,255
                           C470,285 550,240 615,265"/>

    <path class="flow" d="M20,130 C130,70 250,95 350,130 C470,170 540,120 640,150"/>
    <path class="flow" d="M15,205 C120,160 245,180 350,215 C450,250 550,210 650,235"/>
    <path class="flow" d="M40,290 C160,245 280,260 380,295 C500,335 575,285 635,305"/>

    <!-- cyclone-like spirals -->
    <path class="flow" d="M175,225 C145,205 160,170 200,170 C245,170 250,220 215,235
                           C180,250 145,235 150,205"/>
    <path class="flow" d="M455,145 C425,125 440,95 475,100 C515,105 520,150 485,165
                           C450,180 420,160 425,130"/>

    <!-- H dimension -->
    <line x1="-40" y1="70" x2="-40" y2="370" class="line2"/>
    <text x="-95" y="235" class="label">H</text>

    <!-- W dimension -->
    <line x1="0" y1="405" x2="650" y2="405" class="line2"/>
    <text x="310" y="465" class="label">W</text>

    <!-- C dimension -->
    <line x1="670" y1="390" x2="900" y2="245" class="line"/>
    <text x="865" y="335" class="label">C</text>
  </g>

  <!-- formula text -->
  <text x="600" y="600" text-anchor="middle" class="formula">
    ℝ<tspan dy="-18" font-size="32">B×H×W×C</tspan>
  </text>

  <text x="600" y="660" text-anchor="middle" class="small">
    H = 721, W = 1440, C = 80
  </text>

</svg>
'''

Path("weather_tensor.svg").write_text(svg, encoding="utf-8")
print("saved to weather_tensor.svg")