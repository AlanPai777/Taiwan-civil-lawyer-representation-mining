-- 轉 Word 時保留公式編號：整段只有一個帶 \tag{x} 的公式時，把 \tag 拿掉，
-- 改成「公式　(x)」放在同一段，套用置中的「Equation」段落樣式（樣式在 reference_v3.docx 中定義）。
-- pandoc 轉 Word 時不支援 \tag，不處理的話編號會消失。轉 LaTeX 時不使用這個檔案。
function Para(el)
  if #el.content == 1 and el.content[1].t == "Math" and el.content[1].mathtype == "DisplayMath" then
    local text = el.content[1].text
    local tag = text:match("\\tag%{([^}]*)%}")
    if tag then
      local body = text:gsub("\\tag%{[^}]*%}", "")
      local para = pandoc.Para({pandoc.Math("InlineMath", "\\displaystyle " .. body), pandoc.Str("\u{2003}\u{2003}(" .. tag .. ")")})
      return pandoc.Div({para}, {["custom-style"] = "Equation"})
    end
  end
end
