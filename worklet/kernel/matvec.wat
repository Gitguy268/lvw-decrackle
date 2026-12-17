;; LvW-DeCrackle hot loop, hand-written WASM SIMD.
;; matvec(w, x, b, y, rows, cols): y[r] = b[r] + sum_c W[r*cols + c] * x[c]
;; All arguments are byte offsets into the exported memory, except rows and cols (counts; cols % 8 == 0).
(module
  (memory (export "memory") 1)
  (func (export "matvec")
    (param $w i32) (param $x i32) (param $b i32) (param $y i32) (param $rows i32) (param $cols i32)
    (local $r i32) (local $c i32) (local $rb i32) (local $a0 v128) (local $a1 v128)
    (local.set $rb (i32.shl (local.get $cols) (i32.const 2)))
    (block $done
      (loop $row
        (br_if $done (i32.ge_u (local.get $r) (local.get $rows)))
        (local.set $a0 (v128.const f32x4 0 0 0 0))
        (local.set $a1 (v128.const f32x4 0 0 0 0))
        (local.set $c (i32.const 0))
        (block $cdone
          (loop $col
            (br_if $cdone (i32.ge_u (local.get $c) (local.get $rb)))
            (local.set $a0 (f32x4.add (local.get $a0)
              (f32x4.mul (v128.load (i32.add (local.get $w) (local.get $c)))
                         (v128.load (i32.add (local.get $x) (local.get $c))))))
            (local.set $a1 (f32x4.add (local.get $a1)
              (f32x4.mul (v128.load offset=16 (i32.add (local.get $w) (local.get $c)))
                         (v128.load offset=16 (i32.add (local.get $x) (local.get $c))))))
            (local.set $c (i32.add (local.get $c) (i32.const 32)))
            (br $col)))
        (local.set $a0 (f32x4.add (local.get $a0) (local.get $a1)))
        (f32.store (local.get $y)
          (f32.add (f32.load (local.get $b))
            (f32.add (f32.add (f32x4.extract_lane 0 (local.get $a0)) (f32x4.extract_lane 1 (local.get $a0)))
                     (f32.add (f32x4.extract_lane 2 (local.get $a0)) (f32x4.extract_lane 3 (local.get $a0))))))
        (local.set $w (i32.add (local.get $w) (local.get $rb)))
        (local.set $b (i32.add (local.get $b) (i32.const 4)))
        (local.set $y (i32.add (local.get $y) (i32.const 4)))
        (local.set $r (i32.add (local.get $r) (i32.const 1)))
        (br $row)))))
