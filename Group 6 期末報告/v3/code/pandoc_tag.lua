-- 轉 Word 時保留公式編號：pandoc 轉 Word 時不支援 \tag，不處理的話編號會消失。
-- 做法：把 \tag{x} 換成公式尾端的「\qquad (x)」，公式仍是 Word 的獨立公式（分數維持大小，置中）。
-- 轉 LaTeX 時不使用這個檔案。
function Math(el)
  if el.mathtype == "DisplayMath" then
    local tag = el.text:match("\\tag%{([^}]*)%}")
    if tag then
      local body = el.text:gsub("\\tag%{[^}]*%}", "")
      return pandoc.Math("DisplayMath", body .. " \\qquad \\text{(" .. tag .. ")}")
    end
  end
end
