# Dør — Modelo Funcional da Extensão (v3)

Protótipo **interativo e autocontido** (um único `index.html`, sem build nem servidor) que
demonstra a extensão **Dør** rodando sobre um **portal universitário fictício** (Universidade
Aurora). É a evolução "v3": sai do "achar link + halo" (extensão atual) para a **jornada
completa de acessibilidade** das 6 fases do Journey Map do projeto.

> Modelo de demonstração. O portal é fictício (nenhuma instituição real é representada).
> Rótulos honestos: 🟢 funciona aqui · 🟠 planejado (back-end) · ⚪ exemplo.

## Como ver

- **Abrir direto:** dê duplo-clique em `index.html` (ou arraste para o navegador).
- **Artifact (link compartilhável):** publicado em `https://claude.ai/artifact/8DP4KGmPuFQoTVZebfAJQb`.

Atalhos: **Alt+V** abre o Dør e começa a ouvir · teclas **1–4** escolhem uma opção ·
**Enter** chega ao alvo · **Esc** cancela o guia.

## As 6 fases (Journey Map → recurso)

| Fase | Recurso no modelo | Status |
|---|---|---|
| **Acesso** (Access) | Ampliar texto, modo escuro, alto contraste | 🟢 |
| **Percepção** (Perception) | Fonte legível (Atkinson Hyperlegible), espaçamento, reduzir ruído (cookies/pop-up) | 🟢 |
| **Localização** (Discovery) | Busca por voz/texto → ≤4 opções (ranqueador TF-IDF char-ngram on-device) → **halo** que guia o mouse; destacar links/botões | 🟢 |
| **Conteúdo** (Content) | Resumo extrativo; ler em voz alta (TTS Web Speech, com destaque visual); perguntar | 🟢 resumo/leitura · 🟠 perguntas (RAG) |
| **Execução** (Execution) | Guia passo a passo no formulário de inscrição (destaca campo, explica e lê) | 🟢 |
| **Autonomia** (Autonomy) | Perfis rápidos, preferências persistentes (`localStorage`), restaurar/esquecer; "você decide e clica" | 🟢 |

O botão **🗺️ Ver o Mapa da Jornada** (fase Autonomia) abre o mapa 6×8 com barreira →
oportunidade → recurso → evidência da pesquisa, com as ressalvas honestas (requisitos técnicos =
derivados, não implementação afirmada; métricas = propostas, sem resultados).

## Voz (importante)

- **No navegador real / na extensão:** usa a **Web Speech API** (`SpeechRecognition`, pt-BR).
- **No artifact publicado (frame sandbox):** o microfone é bloqueado, então o modelo usa a
  *capability* `dictation` do artifact. Sem ela, a digitação continua 100% funcional.
- A detecção é automática: `dictation` → `SpeechRecognition` → digitação.

## Relação com o resto do projeto

- Evolui a **extensão** (`../../extension/`) — mesmas ideias de halo e ranqueamento, ampliadas.
- Espelha os requisitos do **frontend** (`frontend-streamlit`, "modelo visual").
- As fases Conteúdo (resumo/perguntas) se conectam, em produção, ao **back-end multiagente + RAG**
  (`Projeto-dor-acessibilidade`). Aqui estão mockadas e rotuladas 🟠.

## Próximo passo possível

Portar os módulos JS deste `index.html` (ranqueador, halo, guia de formulário, preferências) para
dentro de `../../extension/` como a extensão v3 real, trocando os mocks 🟠 pelas chamadas ao back-end.
