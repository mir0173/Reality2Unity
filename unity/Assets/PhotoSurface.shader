Shader "Reality2Unity/Photo Surface"
{
    Properties
    {
        _MainTex ("Photo", 2D) = "white" {}
    }
    SubShader
    {
        Tags { "RenderType"="Opaque" }
        Cull Off
        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"

            sampler2D _MainTex;
            struct Varyings
            {
                float4 position : SV_POSITION;
                float2 uv : TEXCOORD0;
                fixed4 color : COLOR;
            };

            Varyings vert(appdata_full vertex)
            {
                Varyings result;
                result.position = UnityObjectToClipPos(vertex.vertex);
                result.uv = vertex.texcoord.xy;
                result.color = vertex.color;
                return result;
            }

            fixed4 frag(Varyings vertex) : SV_Target
            {
                return tex2D(_MainTex, vertex.uv) * vertex.color;
            }
            ENDCG
        }
    }
}
